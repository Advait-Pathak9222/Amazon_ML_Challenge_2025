import os
import numpy as np
from PIL import Image
import requests
from io import BytesIO

# we use CLIP for image embeddings - it gives 512-dim vectors
# that capture both visual and semantic info about products
try:
    import torch
    import clip
    CLIP_AVAILABLE = True
    CLIP_IMPORT_ERROR = None
except ImportError as exc:
    CLIP_AVAILABLE = False
    CLIP_IMPORT_ERROR = exc
_CLIP_WARNING_SHOWN = False


def load_clip_model(device="cpu"):
    """Load CLIP ViT-B/32 model"""
    if not CLIP_AVAILABLE:
        global _CLIP_WARNING_SHOWN
        if not _CLIP_WARNING_SHOWN:
            print(
                "Warning: CLIP is unavailable, using zero image embeddings. "
                f"Original error: {CLIP_IMPORT_ERROR}"
            )
            _CLIP_WARNING_SHOWN = True
        return None, None

    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()
    return model, preprocess


def download_image(url, timeout=10):
    """Download image from url, return PIL Image or None"""
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        img = Image.open(BytesIO(resp.content)).convert("RGB")
        return img
    except Exception:
        return None


def get_image_embedding(img, model, preprocess, device="cpu"):
    """Get CLIP embedding for a single image"""
    if img is None or model is None:
        return np.zeros(512)

    try:
        img_tensor = preprocess(img).unsqueeze(0).to(device)
        with torch.no_grad():
            features = model.encode_image(img_tensor)
        # normalize
        features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().numpy().flatten()
    except Exception:
        return np.zeros(512)


def extract_image_features_batch(image_links, batch_size=32, device="cpu"):
    """
    Process a list of image URLs and return their CLIP embeddings.
    Falls back to zeros if image download fails.
    """
    model, preprocess = load_clip_model(device)
    if model is None:
        return np.zeros((len(image_links), 512))

    all_embeddings = []
    total = len(image_links)

    for i in range(0, total, batch_size):
        batch_links = image_links[i:i + batch_size]
        batch_embs = []

        for url in batch_links:
            img = download_image(url)
            emb = get_image_embedding(img, model, preprocess, device)
            batch_embs.append(emb)

        all_embeddings.extend(batch_embs)

        done = min(i + batch_size, total)
        if done % 500 == 0 or done == total:
            print(f"  Image features: {done}/{total}")

    return np.array(all_embeddings)


def get_basic_image_stats(img):
    """Simple image statistics as fallback features"""
    if img is None:
        return {"img_width": 0, "img_height": 0, "img_brightness": 0.0}

    w, h = img.size
    # average brightness
    arr = np.array(img).mean()

    return {
        "img_width": w,
        "img_height": h,
        "img_brightness": float(arr) / 255.0,
    }
