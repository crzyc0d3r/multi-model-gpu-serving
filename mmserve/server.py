"""HTTP serving layer: one server, one port, every model behind it.

`python main.py serve` starts the server on port 8080.  It is ready when the
health check answers:

    curl http://localhost:8080/readyz   # expect: ok

Routes:
    GET  /readyz    liveness for the whole engine
    GET  /stats     engine statistics (memory, loads, evictions, batching)
    GET  /events    the load/evict/batch event log
    POST /extract   {"model", "items": [...], "params": {...}}
    POST /score     {"model", "query": {...}, "candidates": [...]}
    POST /generate  {"model", "prompt", "max_new_tokens", "json_schema"}
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .catalog import CATALOG
from .engine import InferenceEngine


def make_handler(engine: InferenceEngine, lock: threading.Lock):
    class Handler(BaseHTTPRequestHandler):
        server_version = "mmserve/0.1"

        def _send(self, code: int, body: str, content_type: str = "application/json") -> None:
            data = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, fmt: str, *args) -> None:  # quieter logs
            pass

        def do_GET(self) -> None:
            if self.path == "/readyz":
                self._send(200, "ok", "text/plain")
            elif self.path == "/stats":
                with lock:
                    self._send(200, json.dumps(engine.stats(), indent=2))
            elif self.path == "/events":
                with lock:
                    self._send(200, json.dumps(engine.events, indent=2))
            else:
                self._send(404, json.dumps({"error": f"unknown path {self.path}"}))

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                with lock:
                    if self.path == "/extract":
                        result = engine.extract(body["model"], body["items"], **(body.get("params") or {}))
                    elif self.path == "/score":
                        result = engine.score(body["model"], body["query"], body["candidates"])
                    elif self.path == "/generate":
                        result = engine.generate(
                            body["model"],
                            body["prompt"],
                            max_new_tokens=body.get("max_new_tokens", 512),
                            json_schema=body.get("json_schema"),
                        )
                    else:
                        self._send(404, json.dumps({"error": f"unknown path {self.path}"}))
                        return
                self._send(200, json.dumps({"result": result}))
            except Exception as exc:  # keep one bad request from killing the server
                self._send(400, json.dumps({"error": str(exc)}))

    return Handler


def serve(port: int = 8080, gpu_mem_gb: float | None = None) -> None:
    engine = InferenceEngine(gpu_mem_gb=gpu_mem_gb)
    lock = threading.Lock()
    httpd = ThreadingHTTPServer(("0.0.0.0", port), make_handler(engine, lock))
    print(f"engine serving {len(CATALOG)} catalog models on http://localhost:{port}")
    print(f"simulated GPU memory: {engine.gpu.total_gb:.1f} GB")
    print(f"health check: curl http://localhost:{port}/readyz   # expect: ok")
    print("models load on their first request and stay warm until evicted (LRU).")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down")
    finally:
        httpd.server_close()
