# app.py
import asyncio
import base64
import json
import logging
import math
import os
import re
import sqlite3
import threading
import time
import traceback
from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

import aiohttp
import numpy as np
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Load environment variables from .env if present
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Paths and configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.getenv("DB_PATH", os.path.join(BASE_DIR, "knowledge_base.db"))

# Support API_KEY (primary), AIPIPE_TOKEN, and OPENAI_API_KEY
_RAW_API_KEY = os.getenv("API_KEY") or os.getenv("AIPIPE_TOKEN") or ""
_OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or ""
API_KEY = _RAW_API_KEY or _OPENAI_API_KEY

_DEFAULT_BASE_URL = (
    "https://api.openai.com/v1"
    if (not _RAW_API_KEY and _OPENAI_API_KEY)
    else "https://aipipe.org/openai/v1"
)
API_BASE_URL = (
    os.getenv("API_BASE_URL") or os.getenv("OPENAI_BASE_URL") or _DEFAULT_BASE_URL
).rstrip("/")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")

SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.35"))
MAX_RESULTS = int(os.getenv("MAX_RESULTS", "10"))
MAX_CONTEXT_CHUNKS = int(os.getenv("MAX_CONTEXT_CHUNKS", "3"))
MAX_CHUNKS_PER_TOPIC = int(os.getenv("MAX_CHUNKS_PER_TOPIC", "4"))
LEXICAL_BOOST_WEIGHT = float(os.getenv("LEXICAL_BOOST_WEIGHT", "0.14"))
LEXICAL_MIN_DENSE_SCORE = float(os.getenv("LEXICAL_MIN_DENSE_SCORE", "0.25"))
MAX_CHARS_PER_RESULT = int(os.getenv("MAX_CHARS_PER_RESULT", "3500"))
MAX_TOTAL_CONTEXT_CHARS = int(os.getenv("MAX_TOTAL_CONTEXT_CHARS", "24000"))
REQUEST_DEADLINE_SECONDS = float(os.getenv("REQUEST_DEADLINE_SECONDS", "27.0"))

# Regex helpers
URL_IN_TEXT_RE = re.compile(r"https?://[^\s\"'<>\]\)]+")
TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9._-]*[a-z0-9]|[a-z0-9]{2,}")
FLOAT_DUMP_RE = re.compile(r"(?:-?\d+\.\d+\s*,\s*){8,}")
STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
        "will", "would", "could", "should", "have", "has", "had", "been", "being",
        "what", "when", "where", "which", "who", "how", "why", "can", "not", "but",
        "you", "your", "our", "their", "they", "them", "its", "about", "into",
        "there", "here", "then", "than", "also", "just", "only", "does", "did",
        "use", "using", "used", "one", "two", "all", "any", "some", "more", "most",
        "very", "much", "like", "know", "want", "need", "make", "get", "see",
    }
)
UNCERTAIN_ANSWER_RE = re.compile(
    r"\b("
    r"i don'?t have enough information|"
    r"i do not have enough information|"
    r"i don'?t know|"
    r"i do not know|"
    r"i cannot answer|"
    r"can'?t answer|"
    r"not available in (?:the|my) (?:context|knowledge base)|"
    r"no information available|"
    r"couldn'?t find any relevant information|"
    r"not mentioned in the (?:context|provided)"
    r")\b",
    re.IGNORECASE,
)


# Pydantic models
class QueryRequest(BaseModel):
    question: str
    image: Optional[str] = None


class LinkInfo(BaseModel):
    url: str
    text: str


class QueryResponse(BaseModel):
    answer: str
    links: List[LinkInfo]


# Initialize FastAPI app
app = FastAPI(
    title="TDS Virtual TA API",
    description="RAG API for answering IITM TDS student questions from course content and Discourse posts",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_api_key() -> str:
    return (
        os.getenv("API_KEY")
        or os.getenv("AIPIPE_TOKEN")
        or os.getenv("OPENAI_API_KEY")
        or ""
    ).strip()


def get_auth_header(api_key: str) -> str:
    if api_key.lower().startswith("bearer "):
        return api_key
    return f"Bearer {api_key}"


def get_db_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def ensure_db_schema() -> None:
    if os.path.exists(DB_PATH):
        return
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        """
        CREATE TABLE IF NOT EXISTS discourse_chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            post_id INTEGER,
            topic_id INTEGER,
            topic_title TEXT,
            post_number INTEGER,
            author TEXT,
            created_at TEXT,
            likes INTEGER,
            chunk_index INTEGER,
            content TEXT,
            url TEXT,
            embedding BLOB
        )
        """
    )
    c.execute(
        """
        CREATE TABLE IF NOT EXISTS markdown_chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_title TEXT,
            original_url TEXT,
            downloaded_at TEXT,
            chunk_index INTEGER,
            content TEXT,
            embedding BLOB
        )
        """
    )
    c.execute(
        "CREATE INDEX IF NOT EXISTS idx_discourse_post_chunk ON discourse_chunks(post_id, chunk_index)"
    )
    c.execute(
        "CREATE INDEX IF NOT EXISTS idx_discourse_topic_post ON discourse_chunks(topic_id, post_number, chunk_index)"
    )
    c.execute(
        "CREATE INDEX IF NOT EXISTS idx_markdown_title_chunk ON markdown_chunks(doc_title, chunk_index)"
    )
    conn.commit()
    conn.close()


ensure_db_schema()

if not get_api_key():
    logger.warning(
        "API_KEY / AIPIPE_TOKEN / OPENAI_API_KEY is not set. /query requests will fail until configured."
    )


# ---------------------------------------------------------------------------
# Embedding decoding & in-memory hybrid search index
# ---------------------------------------------------------------------------
def decode_embedding(raw: Any) -> np.ndarray:
    """Decode either compact binary float32 BLOB or legacy JSON-text embedding."""
    if isinstance(raw, (bytes, bytearray, memoryview)):
        data = bytes(raw)
        # Compact float32 binary blobs for standard OpenAI embeddings (e.g. 1536 * 4 = 6144 bytes)
        # may randomly begin with byte 0x5b ('['), so check exact byte-length before trying JSON.
        if data.lstrip()[:1] == b"[":
            try:
                return np.asarray(json.loads(data.decode("utf-8")), dtype=np.float32)
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                pass
        if len(data) > 0 and len(data) % 4 == 0:
            return np.frombuffer(data, dtype=np.float32).copy()
        return np.asarray(json.loads(data.decode("utf-8")), dtype=np.float32)
    if isinstance(raw, str):
        return np.asarray(json.loads(raw), dtype=np.float32)
    return np.asarray(raw, dtype=np.float32)


def tokenize(text: str) -> Set[str]:
    if not text:
        return set()
    tokens = TOKEN_RE.findall(text.lower())
    return {t for t in tokens if len(t) >= 2 and t not in STOPWORDS}


def is_junk_content(content: str) -> bool:
    if not content:
        return True
    stripped = content.strip()
    if len(stripped) < 15:
        return True
    if "cf-error-code" in stripped or "/cdn-cgi/styles/cf.errors.css" in stripped:
        return True
    # Filter raw pasted embedding float arrays that pollute semantic retrieval
    if len(stripped) > 200 and FLOAT_DUMP_RE.search(stripped):
        non_numeric = re.sub(r"[\d.,\-\s\[\]\"'eE+]", "", stripped)
        if len(non_numeric) < len(stripped) * 0.2:
            return True
    return False


def normalize_url(raw_url: Optional[str]) -> str:
    if not raw_url:
        return ""
    url = raw_url.strip().rstrip(".,);]>\"'")
    return url


def extract_frontmatter_metadata(content: str) -> Tuple[str, str]:
    """Fallback parser if markdown_chunks SQL columns are empty."""
    m = re.match(
        r"^---title:\s*(.*?)original_url:\s*(.*?)downloaded_at:\s*(.*?)---",
        content or "",
    )
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return "", ""


class KnowledgeIndex:
    def __init__(self) -> None:
        self.matrix: Optional[np.ndarray] = None  # shape (N, D), L2-normalized float32
        self.records: List[Dict[str, Any]] = []
        self.token_sets: List[Set[str]] = []
        self.idf: Dict[str, float] = {}
        self.discourse_count: int = 0
        self.markdown_count: int = 0
        self.min_date: Optional[str] = None
        self.max_date: Optional[str] = None
        self.db_mtime: Optional[float] = None
        self.loaded_at: Optional[float] = None
        self.load_time_ms: float = 0.0
        self._lock = threading.Lock()

    def ensure_loaded(self) -> None:
        try:
            current_mtime = os.path.getmtime(DB_PATH)
        except OSError:
            current_mtime = None

        if self.matrix is not None and self.db_mtime == current_mtime:
            return

        with self._lock:
            try:
                current_mtime = os.path.getmtime(DB_PATH)
            except OSError:
                current_mtime = None
            if self.matrix is not None and self.db_mtime == current_mtime:
                return
            self._load_locked(current_mtime)

    def _load_locked(self, db_mtime: Optional[float]) -> None:
        t0 = time.perf_counter()
        conn = get_db_connection()
        try:
            cursor = conn.cursor()
            records: List[Dict[str, Any]] = []
            vectors: List[np.ndarray] = []
            token_sets: List[Set[str]] = []
            df: Counter = Counter()
            discourse_count = 0
            markdown_count = 0
            dates: List[str] = []

            # Load Discourse chunks
            cursor.execute(
                """
                SELECT id, post_id, topic_id, topic_title, post_number, author,
                       created_at, likes, chunk_index, content, url, embedding
                FROM discourse_chunks
                WHERE embedding IS NOT NULL
                """
            )
            for row in cursor.fetchall():
                content = row["content"] or ""
                if is_junk_content(content):
                    continue
                try:
                    vec = decode_embedding(row["embedding"])
                except Exception as exc:
                    logger.warning(f"Skipping bad discourse embedding id={row['id']}: {exc}")
                    continue

                url = row["url"] or ""
                if url and not url.startswith("http"):
                    url = f"https://discourse.onlinedegree.iitm.ac.in/t/{url.lstrip('/')}"
                created_at = row["created_at"] or ""
                if created_at:
                    dates.append(created_at[:10])

                rec = {
                    "source": "discourse",
                    "id": row["id"],
                    "post_id": row["post_id"],
                    "topic_id": row["topic_id"],
                    "post_number": row["post_number"],
                    "title": row["topic_title"] or "",
                    "url": normalize_url(url),
                    "content": content,
                    "author": row["author"] or "",
                    "created_at": created_at,
                    "likes": row["likes"] or 0,
                    "chunk_index": row["chunk_index"] or 0,
                }
                records.append(rec)
                vectors.append(vec)
                toks = tokenize(f"{rec['title']} {content}")
                token_sets.append(toks)
                df.update(toks)
                discourse_count += 1

            # Load Markdown chunks (with frontmatter fallback if columns are empty)
            cursor.execute(
                """
                SELECT id, doc_title, original_url, downloaded_at, chunk_index, content, embedding
                FROM markdown_chunks
                WHERE embedding IS NOT NULL
                ORDER BY id
                """
            )
            last_title = ""
            last_url = ""
            for row in cursor.fetchall():
                content = row["content"] or ""
                doc_title = (row["doc_title"] or "").strip()
                original_url = (row["original_url"] or "").strip()

                if not doc_title or not original_url:
                    if (row["chunk_index"] or 0) == 0:
                        fm_title, fm_url = extract_frontmatter_metadata(content)
                        if fm_title:
                            last_title = fm_title
                        if fm_url:
                            last_url = fm_url
                    doc_title = doc_title or last_title
                    original_url = original_url or last_url

                if is_junk_content(content):
                    continue
                try:
                    vec = decode_embedding(row["embedding"])
                except Exception as exc:
                    logger.warning(f"Skipping bad markdown embedding id={row['id']}: {exc}")
                    continue

                if not original_url or not original_url.startswith("http"):
                    slug = re.sub(r"[^a-z0-9]+", "-", doc_title.lower()).strip("-")
                    original_url = f"https://tds.s-anand.net/#/{slug}" if slug else "https://tds.s-anand.net/"

                rec = {
                    "source": "markdown",
                    "id": row["id"],
                    "title": doc_title or "TDS Course Content",
                    "url": normalize_url(original_url),
                    "content": content,
                    "author": "Course Docs",
                    "created_at": row["downloaded_at"] or "",
                    "chunk_index": row["chunk_index"] or 0,
                }
                records.append(rec)
                vectors.append(vec)
                toks = tokenize(f"{rec['title']} {content}")
                token_sets.append(toks)
                df.update(toks)
                markdown_count += 1

            n = len(vectors)
            if n > 0:
                matrix = np.vstack(vectors).astype(np.float32)
                norms = np.linalg.norm(matrix, axis=1, keepdims=True)
                norms = np.where(norms == 0, 1.0, norms)
                matrix /= norms
                idf = {tok: math.log((n + 1.0) / (cnt + 1.0)) + 1.0 for tok, cnt in df.items()}
            else:
                matrix = np.empty((0, 1536), dtype=np.float32)
                idf = {}

            self.matrix = matrix
            self.records = records
            self.token_sets = token_sets
            self.idf = idf
            self.discourse_count = discourse_count
            self.markdown_count = markdown_count
            self.min_date = min(dates) if dates else None
            self.max_date = max(dates) if dates else None
            self.db_mtime = db_mtime
            self.loaded_at = time.time()
            self.load_time_ms = (time.perf_counter() - t0) * 1000.0
            logger.info(
                f"Loaded KnowledgeIndex: {discourse_count} discourse + {markdown_count} markdown chunks "
                f"in {self.load_time_ms:.1f} ms (date range: {self.min_date} to {self.max_date})"
            )
        finally:
            conn.close()


knowledge_index = KnowledgeIndex()


# ---------------------------------------------------------------------------
# HTTP session management (reuse connections with explicit timeouts)
# ---------------------------------------------------------------------------
_http_sessions: Dict[int, aiohttp.ClientSession] = {}


async def get_http_session() -> aiohttp.ClientSession:
    loop = asyncio.get_running_loop()
    loop_id = id(loop)
    session = _http_sessions.get(loop_id)
    if session is None or session.closed:
        connector = aiohttp.TCPConnector(limit=16, ttl_dns_cache=300)
        session = aiohttp.ClientSession(connector=connector)
        _http_sessions[loop_id] = session
    return session


@app.on_event("shutdown")
async def close_http_sessions() -> None:
    for session in list(_http_sessions.values()):
        if not session.closed:
            await session.close()
    _http_sessions.clear()


def remaining_timeout(deadline: float, max_seconds: float, min_seconds: float = 1.5) -> float:
    return max(min_seconds, min(max_seconds, deadline - time.monotonic()))


# ---------------------------------------------------------------------------
# Image MIME detection & multimodal processing
# ---------------------------------------------------------------------------
def normalize_image_data_url(image_input: Optional[str]) -> Optional[str]:
    if not image_input:
        return None
    cleaned = image_input.strip()
    if not cleaned:
        return None
    if cleaned.startswith("data:image/"):
        return cleaned

    # Detect actual image MIME type from base64 header bytes
    mime_type = "image/jpeg"
    try:
        prefix = cleaned[:64]
        pad = (-len(prefix)) % 4
        head = base64.b64decode(prefix + ("=" * pad), validate=False)
        if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
            mime_type = "image/webp"
        elif head.startswith(b"\x89PNG\r\n\x1a\n"):
            mime_type = "image/png"
        elif head.startswith((b"GIF87a", b"GIF89a")):
            mime_type = "image/gif"
        elif head.startswith(b"\xff\xd8\xff"):
            mime_type = "image/jpeg"
    except Exception:
        pass

    return f"data:{mime_type};base64,{cleaned}"


async def describe_image(
    question: str,
    image_data_url: str,
    deadline: float,
    max_retries: int = 2,
) -> Optional[str]:
    api_key = get_api_key()
    url = f"{API_BASE_URL}/chat/completions"
    headers = {
        "Authorization": get_auth_header(api_key),
        "Content-Type": "application/json",
    }
    payload = {
        "model": CHAT_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Extract all relevant text, model names, code, error messages, numbers, "
                            "URLs, and options visible in this screenshot concisely, especially anything "
                            f"related to this student question: {question}"
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            }
        ],
        "max_tokens": 400,
        "temperature": 0.0,
    }

    session = await get_http_session()
    for attempt in range(max_retries):
        try:
            timeout = aiohttp.ClientTimeout(total=remaining_timeout(deadline, 10.0))
            async with session.post(url, headers=headers, json=payload, timeout=timeout) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    desc = data["choices"][0]["message"]["content"].strip()
                    logger.info(f"Extracted image context ({len(desc)} chars)")
                    return desc
                if resp.status == 429 or resp.status >= 500:
                    body = await resp.text()
                    logger.warning(f"Vision API transient error {resp.status}: {body[:200]}")
                    if attempt + 1 < max_retries and deadline - time.monotonic() > 4.0:
                        await asyncio.sleep(0.5 * (attempt + 1))
                        continue
                else:
                    body = await resp.text()
                    logger.error(f"Vision API error {resp.status}: {body[:300]}")
                    return None
        except Exception as exc:
            logger.warning(f"Vision API exception (attempt {attempt + 1}): {exc}")
            if attempt + 1 < max_retries and deadline - time.monotonic() > 4.0:
                await asyncio.sleep(0.5 * (attempt + 1))
    return None


async def get_embedding(text: str, deadline: float, max_retries: int = 2) -> np.ndarray:
    api_key = get_api_key()
    if not api_key:
        raise RuntimeError("API key environment variable is not set")

    url = f"{API_BASE_URL}/embeddings"
    headers = {
        "Authorization": get_auth_header(api_key),
        "Content-Type": "application/json",
    }
    payload = {
        "model": EMBEDDING_MODEL,
        "input": text[:8000],
    }

    session = await get_http_session()
    last_error = "Unknown embedding error"
    for attempt in range(max_retries):
        try:
            timeout = aiohttp.ClientTimeout(total=remaining_timeout(deadline, 8.0))
            async with session.post(url, headers=headers, json=payload, timeout=timeout) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    vec = np.asarray(data["data"][0]["embedding"], dtype=np.float32)
                    norm = np.linalg.norm(vec)
                    if norm > 0:
                        vec /= norm
                    return vec
                body = await resp.text()
                last_error = f"Embedding API status {resp.status}: {body[:300]}"
                if (resp.status == 429 or resp.status >= 500) and attempt + 1 < max_retries:
                    logger.warning(f"{last_error} (retrying)")
                    if deadline - time.monotonic() > 3.0:
                        await asyncio.sleep(0.6 * (attempt + 1))
                        continue
                raise RuntimeError(last_error)
        except Exception as exc:
            last_error = f"Embedding API exception (attempt {attempt + 1}/{max_retries}): {exc}"
            logger.warning(last_error)
            if attempt + 1 < max_retries and deadline - time.monotonic() > 3.0:
                await asyncio.sleep(0.6 * (attempt + 1))
            else:
                raise RuntimeError(last_error)
    raise RuntimeError(last_error)


async def process_multimodal_query(
    question: str,
    image_base64: Optional[str],
    deadline: float,
) -> Tuple[np.ndarray, Optional[str]]:
    image_data_url = normalize_image_data_url(image_base64)
    image_description: Optional[str] = None

    if image_data_url:
        image_description = await describe_image(question, image_data_url, deadline)

    if image_description:
        combined_query = f"{question}\nImage context: {image_description}"
    else:
        combined_query = question

    embedding = await get_embedding(combined_query, deadline)
    return embedding, image_description


# ---------------------------------------------------------------------------
# Fast vectorized hybrid retrieval & chronological context enrichment
# ---------------------------------------------------------------------------
def find_similar_content(
    query_embedding: np.ndarray,
    query_text: str,
) -> List[Dict[str, Any]]:
    knowledge_index.ensure_loaded()
    matrix = knowledge_index.matrix
    if matrix is None or len(knowledge_index.records) == 0:
        return []

    dense_scores = matrix @ query_embedding  # vectorized dot product (<2ms)

    # Lightweight IDF-weighted lexical boost for exact course terms (e.g. GA4, Podman, gpt-3.5-turbo-0125)
    q_tokens = tokenize(query_text)
    q_idf_sum = sum(knowledge_index.idf.get(t, 1.0) for t in q_tokens)

    if q_tokens and q_idf_sum > 0 and LEXICAL_BOOST_WEIGHT > 0:
        lex_boost = np.zeros(len(dense_scores), dtype=np.float32)
        candidate_idxs = np.where(dense_scores >= LEXICAL_MIN_DENSE_SCORE)[0]
        idf_map = knowledge_index.idf
        token_sets = knowledge_index.token_sets
        for idx in candidate_idxs:
            overlap = q_tokens & token_sets[idx]
            if overlap:
                weight = sum(idf_map.get(t, 1.0) for t in overlap) / q_idf_sum
                lex_boost[idx] = LEXICAL_BOOST_WEIGHT * weight
        combined_scores = dense_scores + lex_boost
    else:
        combined_scores = dense_scores

    above = np.where(combined_scores >= SIMILARITY_THRESHOLD)[0]
    if len(above) == 0:
        return []

    # Sort descending by combined hybrid score
    sorted_idxs = above[np.argsort(combined_scores[above])[::-1]]

    # Group by post (discourse) or doc_title (markdown) and cap per-topic dominance
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    topic_counts: Counter = Counter()
    final_results: List[Dict[str, Any]] = []

    for idx in sorted_idxs:
        rec = knowledge_index.records[int(idx)]
        score = float(combined_scores[int(idx)])
        dense = float(dense_scores[int(idx)])

        if rec["source"] == "discourse":
            group_key = f"discourse_{rec['post_id']}"
            topic_key = f"topic_{rec['topic_id']}"
        else:
            group_key = f"markdown_{rec['title']}"
            topic_key = group_key

        if len(grouped.get(group_key, [])) >= MAX_CONTEXT_CHUNKS:
            continue
        if topic_counts[topic_key] >= MAX_CHUNKS_PER_TOPIC:
            continue

        item = dict(rec)
        item["similarity"] = dense
        item["score"] = score
        grouped.setdefault(group_key, []).append(item)
        topic_counts[topic_key] += 1
        final_results.append(item)

        if len(final_results) >= MAX_RESULTS:
            break

    logger.info(
        f"Retrieved {len(final_results)} chunks "
        f"(top score={final_results[0]['score']:.3f}, dense={final_results[0]['similarity']:.3f})"
        if final_results
        else "Retrieved 0 chunks above threshold"
    )
    return final_results


def enrich_with_adjacent_chunks(
    conn: sqlite3.Connection,
    results: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Set[str]]:
    """
    Enrich retrieved chunks in chronological order:
    - Markdown: prev chunk -> current chunk -> next chunk of the same doc_title.
    - Discourse: same-post prev/next chunks plus immediately adjacent posts in the same topic
      so question posts automatically include their TA/peer replies (and vice versa).
    Returns (enriched_results, allowed_urls).
    """
    cursor = conn.cursor()
    enriched_results: List[Dict[str, Any]] = []
    allowed_urls: Set[str] = set()

    for res in results:
        enriched = dict(res)
        if enriched["url"]:
            allowed_urls.add(normalize_url(enriched["url"]))

        sections: List[str] = []

        if res["source"] == "discourse":
            post_id = res["post_id"]
            topic_id = res["topic_id"]
            post_number = res["post_number"]
            chunk_idx = res["chunk_index"]

            # Same-post adjacent chunks in chronological order
            chunk_parts: List[str] = []
            if chunk_idx > 0:
                cursor.execute(
                    "SELECT content FROM discourse_chunks WHERE post_id = ? AND chunk_index = ?",
                    (post_id, chunk_idx - 1),
                )
                prev_row = cursor.fetchone()
                if prev_row and prev_row["content"]:
                    chunk_parts.append(prev_row["content"])

            chunk_parts.append(res["content"])

            cursor.execute(
                "SELECT content FROM discourse_chunks WHERE post_id = ? AND chunk_index = ?",
                (post_id, chunk_idx + 1),
            )
            next_row = cursor.fetchone()
            if next_row and next_row["content"]:
                chunk_parts.append(next_row["content"])

            header = (
                f"Post #{post_number} by {res['author']} ({res['created_at'][:10]}) "
                f"[URL: {res['url']}]"
            )
            if res["title"]:
                header = f"Topic: {res['title']} | {header}"
            sections.append(f"{header}\n{' '.join(chunk_parts)}")

            # Include nearby posts in the same thread (captures Q -> TA reply pairs)
            if topic_id is not None and post_number is not None:
                cursor.execute(
                    """
                    SELECT post_number, author, created_at, url, content
                    FROM discourse_chunks
                    WHERE topic_id = ? AND chunk_index = 0
                      AND post_number IN (?, ?, ?)
                    ORDER BY post_number ASC
                    """,
                    (topic_id, post_number - 1, post_number + 1, post_number + 2),
                )
                for adj in cursor.fetchall():
                    adj_content = (adj["content"] or "").strip()
                    if not adj_content or is_junk_content(adj_content):
                        continue
                    adj_url = normalize_url(adj["url"])
                    if adj_url:
                        allowed_urls.add(adj_url)
                    label = (
                        "Previous post"
                        if adj["post_number"] < post_number
                        else "Reply post"
                    )
                    sections.append(
                        f"[{label} #{adj['post_number']} by {adj['author']} "
                        f"({(adj['created_at'] or '')[:10]}) | URL: {adj_url}]\n"
                        f"{adj_content[:800]}"
                    )
        else:
            title = res["title"]
            chunk_idx = res["chunk_index"]
            chunk_parts = []

            if chunk_idx > 0:
                cursor.execute(
                    "SELECT content FROM markdown_chunks WHERE doc_title = ? AND chunk_index = ?",
                    (title, chunk_idx - 1),
                )
                prev_row = cursor.fetchone()
                if prev_row and prev_row["content"]:
                    chunk_parts.append(prev_row["content"])

            chunk_parts.append(res["content"])

            cursor.execute(
                "SELECT content FROM markdown_chunks WHERE doc_title = ? AND chunk_index = ?",
                (title, chunk_idx + 1),
            )
            next_row = cursor.fetchone()
            if next_row and next_row["content"]:
                chunk_parts.append(next_row["content"])

            sections.append(
                f"Documentation: {title} [URL: {res['url']}]\n{' '.join(chunk_parts)}"
            )

        combined = "\n\n".join(sections)[:MAX_CHARS_PER_RESULT]
        enriched["content"] = combined

        # Allow citing exact URLs explicitly referenced inside the context text
        for found_url in URL_IN_TEXT_RE.findall(combined):
            cleaned_url = normalize_url(found_url)
            if cleaned_url.startswith("http"):
                allowed_urls.add(cleaned_url)

        enriched_results.append(enriched)

    return enriched_results, allowed_urls


# ---------------------------------------------------------------------------
# Answer generation & grounded response parsing
# ---------------------------------------------------------------------------
async def generate_answer(
    question: str,
    enriched_results: List[Dict[str, Any]],
    image_description: Optional[str],
    deadline: float,
    max_retries: int = 2,
) -> str:
    api_key = get_api_key()
    if not api_key:
        raise RuntimeError("API key environment variable is not set")

    context_blocks: List[str] = []
    total_chars = 0
    for idx, res in enumerate(enriched_results, start=1):
        source_type = "Discourse thread" if res["source"] == "discourse" else "Course docs"
        block = f"--- Source {idx} ({source_type}, relevance={res['score']:.3f}) ---\n{res['content']}"
        if total_chars + len(block) > MAX_TOTAL_CONTEXT_CHARS and context_blocks:
            break
        context_blocks.append(block)
        total_chars += len(block)

    context_text = "\n\n".join(context_blocks)
    image_section = f"\n\nExtracted text/details from the attached screenshot:\n{image_description}" if image_description else ""
    date_note = (
        f"Note: The knowledge base covers course posts up to {knowledge_index.max_date}."
        if knowledge_index.max_date
        else ""
    )

    system_prompt = (
        "You are a precise, helpful Virtual Teaching Assistant for the IIT Madras Tools in Data Science (TDS) course. "
        "Answer student questions based ONLY on the provided context. "
        "When replies exist in a Discourse thread, pay close attention to answers from instructors/TAs (e.g., carlton, Jivraj, s.anand, Saransh_Saini). "
        "If the context does not contain enough information to answer accurately (e.g., future dates or topics not covered), "
        'respond with {"answer": "I don\'t have enough information to answer this question.", "links": []}. '
        "Never guess or invent facts, dates, or URLs. "
        "Always copy URLs verbatim from the provided context (including exact reply post URLs or URLs explicitly cited inside a source). "
        'Respond strictly as a JSON object with this schema: {"answer": "string", "links": [{"url": "string", "text": "string"}]}.'
    )

    user_prompt = (
        f"{date_note}\n\n"
        f"Context:\n{context_text}\n\n"
        f"Student question: {question}{image_section}\n\n"
        "Return a concise, accurate JSON response matching {\"answer\": \"...\", \"links\": [{\"url\": \"...\", \"text\": \"...\"}]}."
    )

    url = f"{API_BASE_URL}/chat/completions"
    headers = {
        "Authorization": get_auth_header(api_key),
        "Content-Type": "application/json",
    }
    payload = {
        "model": CHAT_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0.2,
    }

    session = await get_http_session()
    last_error = "Unknown LLM error"
    for attempt in range(max_retries):
        try:
            timeout = aiohttp.ClientTimeout(total=remaining_timeout(deadline, 14.0))
            async with session.post(url, headers=headers, json=payload, timeout=timeout) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    return data["choices"][0]["message"]["content"]
                body = await resp.text()
                last_error = f"LLM API status {resp.status}: {body[:300]}"
                if (resp.status == 429 or resp.status >= 500) and attempt + 1 < max_retries:
                    logger.warning(f"{last_error} (retrying)")
                    if deadline - time.monotonic() > 4.0:
                        await asyncio.sleep(0.6 * (attempt + 1))
                        continue
                raise RuntimeError(last_error)
        except Exception as exc:
            last_error = f"LLM API exception (attempt {attempt + 1}/{max_retries}): {exc}"
            logger.warning(last_error)
            if attempt + 1 < max_retries and deadline - time.monotonic() > 4.0:
                await asyncio.sleep(0.6 * (attempt + 1))
            else:
                raise RuntimeError(last_error)
    raise RuntimeError(last_error)


def _strip_code_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def _filter_and_dedupe_links(
    raw_links: List[Dict[str, Any]],
    allowed_urls: Optional[Set[str]] = None,
) -> List[Dict[str, str]]:
    cleaned: List[Dict[str, str]] = []
    seen: Set[str] = set()
    for item in raw_links:
        if not isinstance(item, dict):
            continue
        url = normalize_url(str(item.get("url", "")))
        if not url.startswith(("http://", "https://")):
            continue
        if allowed_urls and url not in allowed_urls:
            # Allow matching if differing only by trailing slash or a specific sub-fragment/query
            url_no_slash = url.rstrip("/")
            base_match = any(
                u.rstrip("/") == url_no_slash
                or u.startswith(url_no_slash + "?")
                or u.startswith(url_no_slash + "#")
                for u in allowed_urls
            )
            if not base_match:
                continue
        if url in seen:
            continue
        seen.add(url)
        text = str(item.get("text", "")).strip() or "Relevant source reference"
        cleaned.append({"url": url, "text": text[:300]})
    return cleaned


def parse_llm_response(
    response: str,
    allowed_urls: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Parse structured JSON LLM response, falling back to legacy Sources: text parsing."""
    raw = _strip_code_fences(response or "")

    # 1. Preferred: structured JSON object
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and "answer" in parsed:
            answer = str(parsed.get("answer", "")).strip()
            links = _filter_and_dedupe_links(parsed.get("links", []) or [], allowed_urls)
            return {"answer": answer, "links": links}
    except Exception:
        pass

    # 2. Fallback: legacy "Sources:" heading parser
    parts = re.split(r"(?:\*\*)?(?:Sources|Source|References|Reference):(?:\*\*)?", raw, maxsplit=1)
    answer = parts[0].strip()
    raw_links: List[Dict[str, Any]] = []

    if len(parts) > 1:
        for line in parts[1].splitlines():
            line = line.strip()
            if not line:
                continue
            line = re.sub(r"^(?:\d+\.|-|\*)\s*", "", line)
            url_match = re.search(r"https?://[^\s,\]\)\"'>]+", line)
            if not url_match:
                continue
            url = normalize_url(url_match.group(0))
            text_match = re.search(
                r'Text:\s*\[([^\]]+)\]|Text:\s*"([^"]+)"|Text:\s*(.+)$',
                line,
                re.IGNORECASE,
            )
            text = (
                next((g for g in text_match.groups() if g), "").strip()
                if text_match
                else "Source reference"
            )
            raw_links.append({"url": url, "text": text})

    links = _filter_and_dedupe_links(raw_links, allowed_urls)
    return {"answer": answer, "links": links}


# ---------------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------------
@app.get("/")
async def root():
    return {
        "service": "TDS Virtual TA API",
        "endpoints": {
            "POST /query": "Answer a student question (optional base64 image)",
            "POST /api/": "Alias for POST /query",
            "POST /": "Alias for POST /query",
            "GET /health": "Health check and knowledge base stats",
        },
    }


@app.post("/query", response_model=QueryResponse)
@app.post("/api/", response_model=QueryResponse)
@app.post("/api", response_model=QueryResponse)
@app.post("/", response_model=QueryResponse)
async def query_knowledge_base(request: QueryRequest):
    t_start = time.perf_counter()
    deadline = time.monotonic() + REQUEST_DEADLINE_SECONDS

    question = (request.question or "").strip()
    if not question:
        return JSONResponse(status_code=400, content={"error": "Question must not be empty."})

    if not get_api_key():
        logger.error("API key environment variable not set")
        return JSONResponse(
            status_code=500,
            content={"error": "API_KEY environment variable not set"},
        )

    logger.info(
        f"Received query: '{question[:80]}', image_provided={bool(request.image and request.image.strip())}"
    )

    try:
        # 1. Process optional screenshot + generate query embedding
        query_embedding, image_description = await process_multimodal_query(
            question, request.image, deadline
        )

        # 2. Vectorized hybrid search (in-memory float32 matrix)
        search_text = f"{question} {image_description}" if image_description else question
        relevant_results = find_similar_content(query_embedding, search_text)

        if not relevant_results:
            return {
                "answer": "I don't have enough information to answer this question.",
                "links": [],
            }

        # 3. Enrich with chronological adjacent chunks & Discourse reply posts
        conn = get_db_connection()
        try:
            enriched_results, allowed_urls = enrich_with_adjacent_chunks(conn, relevant_results)
        finally:
            conn.close()

        # 4. Generate grounded JSON answer (including extracted screenshot context)
        llm_response = await generate_answer(
            question, enriched_results, image_description, deadline
        )
        result = parse_llm_response(llm_response, allowed_urls)

        # Do not attach spurious links when the assistant says it doesn't know
        if UNCERTAIN_ANSWER_RE.search(result["answer"]):
            result["links"] = []
        elif not result["links"]:
            fallback_links: List[Dict[str, str]] = []
            seen: Set[str] = set()
            for res in relevant_results[:5]:
                url = normalize_url(res["url"])
                if not url or url in seen:
                    continue
                seen.add(url)
                snippet = res["content"][:160].strip()
                if len(res["content"]) > 160:
                    snippet += "..."
                fallback_links.append({"url": url, "text": snippet})
            result["links"] = fallback_links

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        logger.info(
            f"Completed query in {elapsed_ms:.0f} ms "
            f"(answer_len={len(result['answer'])}, links={len(result['links'])})"
        )
        return result
    except Exception as exc:
        logger.error(f"Error processing query: {exc}")
        logger.error(traceback.format_exc())
        return JSONResponse(status_code=500, content={"error": str(exc)})


@app.get("/health")
async def health_check():
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM discourse_chunks")
        discourse_count = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM markdown_chunks")
        markdown_count = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM discourse_chunks WHERE embedding IS NOT NULL")
        discourse_embeddings = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM markdown_chunks WHERE embedding IS NOT NULL")
        markdown_embeddings = cursor.fetchone()[0]
        conn.close()

        return {
            "status": "healthy",
            "database": "connected",
            "api_key_set": bool(get_api_key()),
            "api_base_url": API_BASE_URL,
            "discourse_chunks": discourse_count,
            "markdown_chunks": markdown_count,
            "discourse_embeddings": discourse_embeddings,
            "markdown_embeddings": markdown_embeddings,
            "index_loaded": knowledge_index.matrix is not None,
            "index_load_ms": round(knowledge_index.load_time_ms, 1),
            "discourse_date_range": [knowledge_index.min_date, knowledge_index.max_date],
        }
    except Exception as exc:
        logger.error(f"Health check failed: {exc}")
        return JSONResponse(
            status_code=500,
            content={"status": "unhealthy", "error": str(exc), "api_key_set": bool(get_api_key())},
        )


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("RELOAD", "false").lower() == "true",
    )
