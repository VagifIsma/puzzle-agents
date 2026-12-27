"""Interactive local demo. Run from this folder with Python 3.12."""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs

PORT = 8782
from takim_adi import MyGenerator, MySolver


def render(q):
    puzzle, _ = MyGenerator().generate("queens", "easy", q["seed"] % 10000)
    result = MySolver().solve(puzzle, 5)
    if not result.solved:
        raise ValueError("No solution in time")
    return {"grid": puzzle["regions"], "solution": sorted(result.solution)}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.headers.get("Host") not in (f"127.0.0.1:{PORT}", f"localhost:{PORT}"):
            return self.send_error(403)
        request = urlsplit(self.path)
        if request.path == "/":
            body = Path(__file__).with_name("demo.html").read_bytes()
            mime = "text/html"
        elif request.path == "/data" and self.headers.get("X-Demo") == "local":
            try:
                params = {k: int(v[0]) for k, v in parse_qs(request.query).items()}
                body = json.dumps(render(params)).encode()
                mime = "application/json"
            except (ValueError, IndexError, KeyError, TypeError):
                return self.send_error(400)
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", mime+"; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    print(f"Open http://127.0.0.1:{PORT}", flush=True)
    HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()

