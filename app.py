"""Local web app:  python app.py  then open http://127.0.0.1:8000"""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from model import predict

PAGE = (Path(__file__).parent / "static" / "index.html").read_bytes()


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, kind="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.send(200, PAGE, "text/html")
        else:
            self.send(404, b'{"error":"not found"}')

    def do_POST(self):
        if self.path != "/api/predict":
            return self.send(404, b'{"error":"not found"}')
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 10_000:
                raise ValueError
            text = json.loads(self.rfile.read(size))["text"]
        except (ValueError, KeyError, TypeError):
            return self.send(400, b'{"error":"bad request"}')
        self.send(200, json.dumps(predict(text)).encode())


if __name__ == "__main__":
    print("Open http://127.0.0.1:8000")
    ThreadingHTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
