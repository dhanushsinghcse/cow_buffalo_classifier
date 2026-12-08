"""Cow vs Buffalo classification with two LLM / foundation-model backends.

 clip   : OpenAI CLIP (vision-language model), zero-shot, runs locally, no API key.
 claude : Claude vision LLM through the Anthropic API (needs ANTHROPIC_API_KEY).
 both   : runs both and compares.
"""
import base64
import io
import json
import os
import re
from PIL import Image

LABELS = ["cow", "buffalo"]
PROMPTS = {
    "cow": [
        "a photo of a cow",
        "a cow with short horns, light brown or black and white coat",
        "a Holstein or zebu cow with a hump on its back",
        "a domestic cattle cow standing in a field",
    ],
    "buffalo": [
        "a photo of a buffalo",
        "a water buffalo with long swept-back curved horns",
        "a heavy black or dark grey buffalo with sparse hair",
        "an Indian water buffalo standing in mud or water",
    ],
}
_clip = None


def _load_clip():
    global _clip
    if _clip is None:
        from transformers import CLIPModel, CLIPProcessor
        name = os.getenv("CLIP_MODEL", "openai/clip-vit-base-patch32")
        _clip = (CLIPModel.from_pretrained(name).eval(), CLIPProcessor.from_pretrained(name))
    return _clip


def classify_clip(path):
    import torch
    model, proc = _load_clip()
    img = Image.open(path).convert("RGB")
    texts = [p for l in LABELS for p in PROMPTS[l]]
    inputs = proc(text=texts, images=img, return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = model(**inputs).logits_per_image[0]
    n = len(PROMPTS["cow"])
    per_label = torch.stack([logits[i * n:(i + 1) * n].mean() for i in range(len(LABELS))])
    probs = torch.softmax(per_label, 0).tolist()
    best = max(range(2), key=lambda i: probs[i])
    return {"backend": "clip", "label": LABELS[best], "confidence": round(probs[best], 3),
            "probs": dict(zip(LABELS, [round(p, 3) for p in probs])),
            "reason": "CLIP zero-shot similarity between image and text descriptions"}


def classify_claude(path):
    import anthropic
    img = Image.open(path).convert("RGB")
    img.thumbnail((1024, 1024))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode()
    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5"),
        max_tokens=400,
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}},
            {"type": "text", "text": (
                "Is the animal in this image a COW (cattle) or a BUFFALO (water buffalo)? "
                "Look at horn shape, coat colour, body build, hump, hair and surroundings. "
                'Reply ONLY with JSON: {"label":"cow"|"buffalo","confidence":0-1,"reason":"one sentence"}')}]}])
    text = "".join(b.text for b in msg.content if b.type == "text")
    data = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
    label = data["label"].lower()
    if label not in LABELS:
        label = "cow" if "cow" in label else "buffalo"
    return {"backend": "claude", "label": label, "confidence": round(float(data.get("confidence", 0)), 3),
            "probs": {}, "reason": data.get("reason", "")}


def classify(path, backend="clip"):
    """Return list of result dicts (one per backend used)."""
    if backend == "both":
        out = []
        for fn in (classify_clip, classify_claude):
            try:
                out.append(fn(path))
            except Exception as e:  # keep going if one backend is unavailable
                out.append({"backend": fn.__name__.split("_")[1], "error": str(e)})
        return out
    fn = classify_claude if backend == "claude" else classify_clip
    return [fn(path)]
