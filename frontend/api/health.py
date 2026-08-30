from http.server import BaseHTTPRequestHandler
import json
import sys

class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        info = {"ok": True, "python": sys.version}
        try:
            import torch
            info["torch"] = torch.__version__
        except Exception as e:
            info["torch_error"] = str(e)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(info).encode())
