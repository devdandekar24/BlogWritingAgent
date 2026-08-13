from __future__ import annotations

import os
import re
import time
import requests
from typing import Optional

def safe_slug(title: str) -> str:
    """Format string to a safe filesystem slug."""
    s = title.strip().lower()
    s = re.sub(r"[^a-z0-9 _-]+", "", s)
    s = re.sub(r"\s+", "_", s).strip("_")
    return s or "blog"

# Endpoints to attempt for free image generation
HF_ENDPOINTS = [
    "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell",
    "https://router.huggingface.co/hf-inference/models/stabilityai/stable-diffusion-3.5-medium",
    "https://router.huggingface.co/hf-inference/models/runwayml/stable-diffusion-v1-5",
]

def generate_image_bytes(prompt: str, width: int = 1024, height: int = 1024) -> Optional[bytes]:
    """
    Returns raw image bytes using Hugging Face Inference API.
    Fails softly by returning None if API key is missing or model endpoints fail,
    ensuring blog generation flow never crashes.
    """
    api_key = os.environ.get("HUGGING_FACE_API_KEY")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    payload = {"inputs": prompt}

    for url in HF_ENDPOINTS:
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=15)
            if resp.status_code == 200 and "image" in resp.headers.get("content-type", "image"):
                return resp.content
        except Exception:
            continue

    # Fallback to Pollinations free image API if Hugging Face model endpoints fail
    try:
        clean_prompt = requests.utils.quote(prompt[:200])
        pollinations_url = f"https://image.pollinations.ai/prompt/{clean_prompt}?width={width}&height={height}&nologo=true"
        resp = requests.get(pollinations_url, timeout=20)
        if resp.status_code == 200 and len(resp.content) > 1000:
            return resp.content
    except Exception:
        pass

    return None
