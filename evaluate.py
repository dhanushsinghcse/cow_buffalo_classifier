"""Evaluate a backend on dataset/cow and dataset/buffalo.  python evaluate.py clip 50"""
import sys
from pathlib import Path
from classifier import classify, LABELS

DATASET = Path(__file__).parent / "dataset"
EXT = {".jpg", ".jpeg", ".png", ".webp"}


def evaluate(backend="clip", limit=50, log=print):
    cm = {t: {p: 0 for p in LABELS} for t in LABELS}
    total = 0
    for truth in LABELS:
        files = [f for f in sorted((DATASET / truth).glob("*")) if f.suffix.lower() in EXT][:limit]
        if not files:
            log(f"[warn] no images in dataset/{truth}")
        for f in files:
            try:
                r = classify(str(f), backend)[0]
                if "error" in r:
                    log(f"[error] {f.name}: {r['error']}")
                    continue
            except Exception as e:
                log(f"[error] {f.name}: {e}")
                continue
            cm[truth][r["label"]] += 1
            total += 1
            log(f"{f.name:30s} truth={truth:8s} pred={r['label']:8s} conf={r['confidence']}")
    correct = sum(cm[l][l] for l in LABELS)
    log("-" * 50)
    log(f"images: {total}   accuracy: {correct / total * 100:.1f}%" if total else "no images evaluated")
    log("confusion matrix (rows=truth, cols=pred):")
    log(f"{'':10s}" + "".join(f"{l:>10s}" for l in LABELS))
    for t in LABELS:
        log(f"{t:10s}" + "".join(f"{cm[t][p]:>10d}" for p in LABELS))
    return cm


if __name__ == "__main__":
    evaluate(sys.argv[1] if len(sys.argv) > 1 else "clip", int(sys.argv[2]) if len(sys.argv) > 2 else 50)
