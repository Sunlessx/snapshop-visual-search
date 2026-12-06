import io

import numpy as np
from PIL import Image

from .config import settings

# CLIP is ~600MB, so it is only loaded the first time we need it
_model = None
_processor = None


def _load_model():
    global _model, _processor
    if _model is None:
        import torch
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

        _model = CLIPVisionModelWithProjection.from_pretrained(settings.clip_model_name)
        _processor = CLIPImageProcessor.from_pretrained(settings.clip_model_name)
        _model.eval()
        _model.to(torch.device(settings.clip_device))
    return _model, _processor


def embed_image_bytes(image_bytes: bytes) -> np.ndarray:
    import torch

    model, processor = _load_model()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        features = outputs.image_embeds  # shape: (1, 512)
        # normalize so inner product in faiss gives cosine similarity
        features = features / features.norm(dim=-1, keepdim=True)
    return features[0].cpu().numpy().astype(np.float32)


def embed_image_url(url: str) -> np.ndarray:
    import httpx

    response = httpx.get(url, timeout=15.0, follow_redirects=True)
    response.raise_for_status()
    return embed_image_bytes(response.content)
