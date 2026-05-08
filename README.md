# scraping-web-api

Minimal FastAPI server using [Scrapling](https://github.com/D4Vinci/Scrapling).

## Install

```bash
pip install -e .
scrapling install
```

Notes:
- Embeddings are generated locally using `sentence-transformers`.
- Default local model: `all-MiniLM-L6-v2`.

## Run

Start Qdrant first:

```bash
docker compose up -d
```

Optional env vars (defaults shown):

- `QDRANT_HOST=localhost`
- `QDRANT_PORT=6333`
- `QDRANT_COLLECTION=websites`

Then run the API:

```bash
uvicorn app:app --reload
```

## Usage

Example request:

```bash
GET /scrape?url=https://example.com
```

## Response shape

The API uses `DynamicFetcher.fetch(url, network_idle=True)`, generates embeddings locally, and stores them in Qdrant collection `websites` (or `QDRANT_COLLECTION` if overridden).

```json
{
  "url": "https://example.com",
  "collection": "websites",
  "count": 2,
  "ids": [
    "4f0d6a2d-fb13-4f52-b1d6-3f31f213d7a8",
    "38f9fe94-f38c-4f17-9c2f-7a0881cd26ca"
  ]
}
```

- Each upserted point stores payload with `url`, `chunk`, and `chunk_index`.
- The collection is created automatically if it does not exist, using the embedding vector size from the local model.

## What "cleansing / chunking / dedup" means here

- **Cleansing**: extract visible text from parsed HTML, ignore non-visible/script/style content, normalize whitespace, collapse excessive blank lines, keep normal URLs, and remove tracking/analytics URLs or boilerplate such as GTM / `gtag(...)` snippets.
- **Chunking**: build readable chunks up to ~800 characters by grouping paragraphs; if a paragraph is too long, split by sentence boundaries and pack into chunk-size windows.
- **Deduplication**: remove exact duplicate chunks while preserving first-seen order.

## URL filtering rules

- Normal URLs are preserved in the final chunks.
- Links found in anchors are preserved next to their anchor text when relevant.
- Tracking/analytics URLs and boilerplate such as Google Tag Manager / `gtag(...)` snippets are removed.
