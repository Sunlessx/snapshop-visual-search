# SnapShop: visual product search

Take a photo of a piece of clothing (or any product), send it to the API, and get back the most similar items from one or more shop catalogs.

> Work in progress: the full README (API, indexing, Docker, configuration) will follow once the pieces below are done.

## How it works

```
Client → POST /search (image + optional list of shops)
            │
            ▼
        FastAPI (port 8100)
            │
   ┌────────┼─────────────────┐
   ▼        ▼                 ▼
 CLIP    FAISS          product sources
(local) (in memory)   Typesense / CSV / JSON feeds
```

1. **CLIP** (ViT-B/32, runs on the machine, no paid API) turns the photo into a vector of 512 numbers.
2. **FAISS** (`IndexFlatIP`) compares that vector with every product vector and keeps the closest ones (cosine similarity, exact search).
3. The API returns those products with their name, image, price, shop and link.

## Status

- [x] Project scaffold, settings (`config.py`) and response models (`schemas.py`)
- [x] CLIP embedder and Redis cache
- [x] FAISS index store
- [x] Product sources (Typesense and feeds)
- [ ] Indexing script
- [ ] FastAPI app
- [ ] Test-data script
- [ ] Live web search
- [ ] Docker and full documentation
