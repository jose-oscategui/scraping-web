from html.parser import HTMLParser
import re
from uuid import uuid4
import os

from fastapi import FastAPI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from scrapling.fetchers import DynamicFetcher
from sentence_transformers import SentenceTransformer

app = FastAPI()
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "websites")
_embedding_model: SentenceTransformer | None = None
_qdrant_client: QdrantClient | None = None

TRACKING_SNIPPET_RE = re.compile(
    r"(www\.)?googletagmanager\.com/gtag/js\?id=[^\s]+"
    r"|window\.dataLayer\s*=\s*window\.dataLayer\s*\|\|\s*\[\]"
    r"|function\s+gtag\s*\(\)\s*\{dataLayer\.push\(arguments\);\}"
    r"|gtag\('js',\s*new\s+Date\(\)\);"
    r"|gtag\('config',\s*'[^']+'\);"
)


def is_tracking_text(value: str) -> bool:
    return bool(TRACKING_SNIPPET_RE.search(value))


class VisibleTextParser(HTMLParser):
    _BLOCK_TAGS = {
        "address",
        "article",
        "aside",
        "blockquote",
        "br",
        "dd",
        "div",
        "dl",
        "dt",
        "figcaption",
        "figure",
        "footer",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "li",
        "main",
        "nav",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "td",
        "th",
        "tr",
        "ul",
    }
    _SKIP_TAGS = {"script", "style", "noscript", "svg", "canvas"}

    def __init__(self, origin_url: str) -> None:
        super().__init__()
        self._origin_url = origin_url
        self._skip_depth = 0
        self._parts: list[str] = []
        self._anchor_href: str | None = None
        self._anchor_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth == 0 and tag == "a":
            self._anchor_href = dict(attrs).get("href")
            self._anchor_parts = []
        if self._skip_depth == 0 and tag in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._skip_depth == 0 and tag == "a":
            anchor_text = " ".join(part.strip() for part in self._anchor_parts if part.strip())
            if anchor_text:
                self._parts.append(anchor_text)
                if self._anchor_href and not is_tracking_text(self._anchor_href):
                    if self._anchor_href not in anchor_text:
                        self._parts.append(f" ({self._anchor_href})")
            elif self._anchor_href and not is_tracking_text(self._anchor_href):
                self._parts.append(self._anchor_href)
            self._anchor_href = None
            self._anchor_parts = []
        if self._skip_depth == 0 and tag in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data.strip() and self._anchor_href is not None:
            self._anchor_parts.append(data)
        elif self._skip_depth == 0 and data.strip():
            self._parts.append(data)

    def text(self) -> str:
        return "".join(self._parts)


def extract_visible_text(html: str, origin_url: str) -> str:
    parser = VisibleTextParser(origin_url)
    parser.feed(html)
    parser.close()
    return parser.text()


def normalize_text(raw_text: str) -> str:
    text = raw_text.replace("\xa0", " ")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def filter_urls(text: str) -> str:
    return TRACKING_SNIPPET_RE.sub("", text)


def chunk_text(text: str, max_chars: int = 800) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            sentences = re.split(r"(?<=[.!?])\s+", paragraph)
            for sentence in sentences:
                sentence = sentence.strip()
                if not sentence:
                    continue
                if not current:
                    current = sentence
                elif len(current) + 1 + len(sentence) <= max_chars:
                    current = f"{current} {sentence}"
                else:
                    chunks.append(current)
                    current = sentence
            continue

        if not current:
            current = paragraph
        elif len(current) + 2 + len(paragraph) <= max_chars:
            current = f"{current}\n\n{paragraph}"
        else:
            chunks.append(current)
            current = paragraph

    if current:
        chunks.append(current)

    return chunks


def dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    unique_items: list[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        unique_items.append(item)
    return unique_items


def get_embedding_model() -> SentenceTransformer:
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedding_model


def embed_chunks(chunks: list[str]) -> list[list[float]]:
    if not chunks:
        return []
    vectors = get_embedding_model().encode(chunks)
    return vectors.tolist()


def get_qdrant_client() -> QdrantClient:
    global _qdrant_client
    if _qdrant_client is None:
        _qdrant_client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    return _qdrant_client


def ensure_collection() -> None:
    client = get_qdrant_client()
    if client.collection_exists(collection_name=QDRANT_COLLECTION):
        return
    vector_size = get_embedding_model().get_sentence_embedding_dimension()
    client.create_collection(
        collection_name=QDRANT_COLLECTION,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )


def store_embeddings(url: str, chunks: list[str], embeddings: list[list[float]]) -> list[str]:
    ensure_collection()
    ids = [str(uuid4()) for _ in embeddings]
    points = [
        PointStruct(
            id=point_id,
            vector=vector,
            payload={"url": url, "chunk": chunk, "chunk_index": index},
        )
        for index, (point_id, chunk, vector) in enumerate(zip(ids, chunks, embeddings))
    ]
    if points:
        get_qdrant_client().upsert(collection_name=QDRANT_COLLECTION, points=points)
    return ids


@app.get("/scrape")
def scrape(url: str) -> dict[str, str | int | list[str]]:
    result = DynamicFetcher.fetch(url, network_idle=True)
    html = result.body.decode("utf-8", errors="replace")
    visible_text = extract_visible_text(html, url)
    cleaned = normalize_text(filter_urls(visible_text))
    chunks = chunk_text(cleaned)
    deduped_chunks = dedupe_preserve_order(chunks)
    embeddings = embed_chunks(deduped_chunks)
    ids = store_embeddings(url=url, chunks=deduped_chunks, embeddings=embeddings)
    return {
        "url": url,
        "collection": QDRANT_COLLECTION,
        "count": len(ids),
        "ids": ids,
    }
