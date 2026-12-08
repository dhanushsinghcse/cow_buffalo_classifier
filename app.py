"""Flask app with a terminal-style output for cow vs buffalo classification.
Run: python app.py -> http://127.0.0.1:5001
"""
import os
import tempfile
import time
from flask import Flask, render_template, request, jsonify
from classifier import classify
from evaluate import evaluate

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/classify", methods=["POST"])
def api_classify():
    f = request.files.get("image")
    backend = request.form.get("backend", "clip")
    if not f:
        return jsonify(lines=["[error] no image uploaded"]), 400
    suffix = os.path.splitext(f.filename)[1] or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as t:
        f.save(t.name)
    lines = [f"$ classify --backend {backend} {f.filename}", "loading model / calling LLM ..."]
    start = time.time()
    try:
        for r in classify(t.name, backend):
            if "error" in r:
                lines.append(f"[{r['backend']}] ERROR: {r['error']}")
                continue
            lines.append(f"[{r['backend']}] prediction : {r['label'].upper()}  (confidence {r['confidence']*100:.1f}%)")
            if r["probs"]:
                lines.append(f"[{r['backend']}] probs      : {r['probs']}")
            lines.append(f"[{r['backend']}] reason     : {r['reason']}")
    except Exception as e:
        lines.append(f"[error] {e}")
    finally:
        os.unlink(t.name)
    lines.append(f"done in {time.time()-start:.2f}s")
    return jsonify(lines=lines)


@app.route("/api/evaluate", methods=["POST"])
def api_evaluate():
    backend = request.form.get("backend", "clip")
    limit = int(request.form.get("limit", 20))
    lines = [f"$ python evaluate.py {backend} {limit}"]
    evaluate(backend, limit, log=lines.append)
    return jsonify(lines=lines)


if __name__ == "__main__":
    app.run(debug=True, port=5001)
