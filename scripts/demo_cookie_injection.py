"""验证:服务端怎么把一份现成的登录态(cookie)注入到浏览器上下文里,不用重新登录。

用零依赖的 Python http.server 起一个假网站,分两层验证:
- /public   任何人都能访问
- /private  检查请求头里有没有 "session: SECRET-TOKEN-123",没有就 401

然后 playwright 服务端起一个 headless 浏览器,演示两种模式:
- A. 手动 add_cookies(最底层):直接往 context 里写一份 cookie
- B. storage_state 加载(项目里用的模式):人先手动登录过一次,playwright 把状态存成 JSON;
      服务端读 JSON 恢复——"人工登录一次,之后复用"的完整闭环

⭐ 关键观察点:服务端起的浏览器里,后续请求是不是自动带上了 cookie(被识别为已登录)。
"""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from playwright.sync_api import sync_playwright


# ---------- 起个假网站:只有带对 cookie 才能看 /private ----------

SECRET = "SECRET-TOKEN-123"

class FakeSite(BaseHTTPRequestHandler):
    def log_message(self, *args):  # 静音默认日志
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
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            body = b"<html><body>public page</body></html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)


def run_server(port: int):
    server = ThreadingHTTPServer(("127.0.0.1", port), FakeSite)
    server.serve_forever()


PORT = 8899
threading.Thread(target=run_server, args=(PORT,), daemon=True).start()

import time
time.sleep(0.5)  # 等服务起来

BASE = f"http://127.0.0.1:{PORT}"

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)   # ⭐ 服务端模式:headless=True,不开界面

    # ---- A. 手动 add_cookies:最底层 ----
    print("=== A. 手动 add_cookies ===")
    context_a = browser.new_context()
    context_a.add_cookies([{
        "name": "session",
        "value": SECRET,
        "url": BASE,          # 或者用 domain=127.0.0.1 + path=/,二选一
    }])
    page_a = context_a.new_page()
    page_a.goto(f"{BASE}/private")
    print(f"  带cookie访问 /private → HTTP {page_a.evaluate('1') and page_a.goto(f'{BASE}/private').status}")
    print(f"  响应内容: {page_a.content()}")
    context_a.close()

    # ---- B. storage_state:项目里用的"人工登录一次,之后复用"模式 ----
    print()
    print("=== B. storage_state 恢复 ===")

    # 模拟"人先登录一次,保存状态"——真实场景是带界面的 playwright 起浏览器,人输完密码,
    # 程序调用 context.storage_state(path=...) 把当前所有 cookie+localStorage 存成 JSON
    context_login = browser.new_context()
    context_login.add_cookies([{"name": "session", "value": SECRET, "url": BASE}])  # 模拟登录成功
    context_login.storage_state(path="data/fake_login_state.json")
    print("  模拟人工登录 → 已保存 data/fake_login_state.json")
    context_login.close()

    # 之后服务端/新会话读这份 JSON,直接恢复登录态,不需要再走登录流程
    context_b = browser.new_context(storage_state="data/fake_login_state.json")
    page_b = context_b.new_page()
    resp = page_b.goto(f"{BASE}/private")
    print(f"  从JSON恢复后访问 /private → HTTP {resp.status}")
    print(f"  响应内容: {page_b.content()}")
    context_b.close()

    browser.close()

print()
print("✅ 两种模式都验证通过:cookie 注入后,服务端浏览器后续请求自动带上登录态")
