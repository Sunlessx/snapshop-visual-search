from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

from .config import settings
from .embedder import embed_image_bytes
from .index_store import IndexStore
from .redis_cache import cache_get, cache_set, hash_bytes
from .schemas import ProductMatch, SearchResponse

SEARCH_TTL = 3600  # 1h, the indexer clears these anyway after a rebuild

store = IndexStore(settings.index_path, settings.metadata_path)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # load the index once at startup, if it's not built yet /search returns 503
    if store.index_path.exists() and store.metadata_path.exists():
        store.load()
    yield


app = FastAPI(title="SnapShop", version="1.1.0", lifespan=lifespan)

# images downloaded by scripts/make_test_feed.py, so results can be opened in the browser
IMAGES_DIR = Path("data/images")
if IMAGES_DIR.is_dir():
    app.mount("/images", StaticFiles(directory=IMAGES_DIR), name="images")

ALLOWED_MIME = {"image/jpeg", "image/png", "image/webp"}


@app.get("/health")
def health():
    return {"status": "ok", "indexed_products": store.total}


@app.get("/sources")
def list_sources():
    # how many products we have from each dataset
    return {"sources": store.source_counts()}


@app.post("/search", response_model=SearchResponse)
async def search(
    image: UploadFile = File(...),
    top_k: int = Form(10),
    sources: str | None = Form(None),  # e.g. "shein,temu", empty = search everything
):
    data = await image.read()

    if len(data) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="Image too large (max 10 MB)")

    if image.content_type not in ALLOWED_MIME:
        raise HTTPException(status_code=400, detail="Only JPEG, PNG, WebP accepted")

    if not store.is_loaded:
        raise HTTPException(status_code=503, detail="Index not ready — run scripts/index_catalog.py first")

    k = max(1, min(top_k, settings.search_top_k))
    wanted = {s.strip() for s in sources.split(",") if s.strip()} if sources else None

    # same image + same k + same shops -> same answer, so cache on all three
    embed_h = hash_bytes(data)
    src_key = ",".join(sorted(wanted)) if wanted else "all"
    search_key = f"img:search:{embed_h}:{k}:{src_key}"
    hits = cache_get(search_key)
    if hits is None:
        embedding = embed_image_bytes(data)
        hits = store.search(embedding, top_k=k, sources=wanted)
        cache_set(search_key, hits, SEARCH_TTL)

    results = [_to_match(h) for h in hits]
    return SearchResponse(results=results, count=len(results))


def _to_match(h: dict) -> ProductMatch:
    return ProductMatch(
        product_id=str(h.get("product_id", h.get("id", ""))),
        name=h.get("name", ""),
        img=h.get("img", ""),
        selling_price=float(h.get("selling_price") or 0),
        discount_price=float(h["discount_price"]) if h.get("discount_price") else None,
        score=h.get("score"),
        source=h.get("source", "main"),
        url=h.get("url"),
    )
