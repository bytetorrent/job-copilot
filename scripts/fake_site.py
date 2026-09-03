"""假网站:验证 cookie 注入(独立于 playwright,纯 http.server)。

- /public   任何人可访问
- /private  请求头 Cookie 里必须含 session=SECRET-TOKEN-123,否则 401

用法: uv run python scripts/fake_site.py   (前台运行,Ctrl+C 停止)
"""
from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

SECRET = "SECRET-TOKEN-123"


class FakeSite(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/private":
            cookies = self.headers.get("Cookie", "")
            if f"session={SECRET}" in cookies:
                body = json.dumps({"ok": True, "data": "机密数据", "user": "user-001"}).encode()
                self.send_response(200)
            else:
                body = json.dumps({"ok": False, "error": "未登录"}).encode()
                self.send_response(401)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            body = "<html><body>public page</body></html>".encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)


if __name__ == "__main__":
    print("fake site on http://127.0.0.1:8899  (Ctrl+C 停止)")
    ThreadingHTTPServer(("127.0.0.1", 8899), FakeSite).serve_forever()
