"""Phase 6: live drawing demo.

Run:  python -m demo.server            then open http://localhost:8000

Draw with the mouse (or a finger / pen on a touch screen). Every time you
lift the pen, the browser sends all strokes so far to this server, and both
models (the partial-trained CNN and GRU) answer with their top 3 guesses.

Only Python's built-in web server is used, so there is nothing extra to install.
"""
import argparse
import base64
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from PIL import Image

from src.config import CATEGORIES, RUNS_DIR
from src.data import collate_sequences
from src.models import build
from src.sketch import render, simplify_raw, to_sequence

HERE = Path(__file__).resolve().parent


def pick_checkpoint(arch, condition):
    """Use the seed with the best validation score."""
    best, best_path = -1, None
    for d in RUNS_DIR.glob(f"{arch}_{condition}_seed*"):
        h = d / "history.json"
        if (d / "best.pt").exists():
            # a run that is still training has no history yet: use it only as a fallback
            score = json.loads(h.read_text())["best_val_mean"] if h.exists() else 0.0
            if score > best:
                best, best_path = score, d / "best.pt"
    if best_path is None:
        raise SystemExit(f"No trained {arch}/{condition} model in {RUNS_DIR}. "
                         "Run scripts/run_all.sh (or download the checkpoints) first.")
    return best_path


class Models:
    def __init__(self, condition):
        self.models = {}
        for arch in ("cnn", "gru"):
            m = build(arch)
            path = pick_checkpoint(arch, condition)
            m.load_state_dict(torch.load(path, map_location="cpu"))
            self.models[arch] = m.eval()
            print(f"loaded {arch}: {path.parent.name}")

    @torch.no_grad()
    def predict(self, raw_strokes):
        strokes = simplify_raw(raw_strokes)
        img = render(strokes)
        out = {}
        logits_cnn = self.models["cnn"](torch.from_numpy(img).float()[None, None] / 255.0)
        seq = torch.from_numpy(to_sequence(strokes))
        logits_gru = self.models["gru"](*collate_sequences([seq]))
        for name, logits in (("cnn", logits_cnn), ("gru", logits_gru)):
            p = logits.softmax(1)[0]
            top = p.topk(3)
            out[name] = [{"label": CATEGORIES[i], "prob": round(float(v), 4)}
                         for v, i in zip(top.values, top.indices)]
        buf = io.BytesIO()
        Image.fromarray(img).resize((144, 144), Image.Resampling.NEAREST).save(buf, "PNG")
        out["cnn_input"] = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        out["n_strokes"] = len(strokes)
        return out


def make_handler(models):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/categories":
                self._send(200, json.dumps(CATEGORIES).encode(), "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/predict":
                return self._send(404, b"not found", "text/plain")
            try:
                n = int(self.headers.get("Content-Length", 0))
                strokes = json.loads(self.rfile.read(n))["strokes"]
                strokes = [s for s in strokes if len(s[0]) >= 1]
                if not strokes:
                    raise ValueError("no strokes")
                body = json.dumps(models.predict(strokes)).encode()
                self._send(200, body, "application/json")
            except Exception as e:  # keep the demo alive whatever happens
                self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--condition", default="partial", choices=["partial", "complete"])
    a = ap.parse_args()
    models = Models(a.condition)
    print(f"Demo running: open http://localhost:{a.port}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(models)).serve_forever()


if __name__ == "__main__":
    main()
