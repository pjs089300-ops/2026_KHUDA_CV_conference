"""이 컴퓨터에서 앱을 여는 서버: python serve.py 후 http://localhost:8134/app/"""
import functools
import http.server
import pathlib


class Handler(http.server.SimpleHTTPRequestHandler):
    # 윈도우 레지스트리에 따라 js 형식이 틀리게 나가는 일을 막는다
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm"}

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


if __name__ == "__main__":
    root = str(pathlib.Path(__file__).parent)
    print("http://localhost:8134/app/  (끝내기: Ctrl+C)")
    http.server.ThreadingHTTPServer(("127.0.0.1", 8134), functools.partial(Handler, directory=root)).serve_forever()
