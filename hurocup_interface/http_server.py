#!/usr/bin/env python3
"""靜態網頁伺服器：一般檔案從本目錄（hurocup_interface）出，
但 /strategy.js 直接即時讀取 src/strategy/strategy/strategy.js 的內容再回傳，
這個檔案的內容會一直變動，複製一份或用 symlink 都會遇到內容過期/傳輸不保留
symlink 的問題，改成每次請求都重新讀取最新內容就沒有這個問題。
"""
import http.server
import os
import re
import sys

HUROCUP_DIR = os.path.dirname(os.path.realpath(__file__))
STRATEGY_JS_PATH = os.path.join(HUROCUP_DIR, '..', 'src', 'strategy', 'strategy', 'strategy.js')


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=HUROCUP_DIR, **kwargs)

    def do_GET(self):
        if self.path == '/strategy.js':
            self.serve_strategy_js()
            return
        if self.headers.get('Range') and self.serve_range():
            return
        super().do_GET()

    def serve_range(self):
        """支援 Range: bytes=開始-結束（單一範圍）。

        瀏覽器播影片要跳到中間（首頁「比賽項目」的影片片段 #t=開始,結束）時會送 Range，
        SimpleHTTPRequestHandler 不支援，影片就只能從頭播。只處理一般檔案的單一範圍，
        其他情況回傳 False，交回原本的處理方式。
        """
        m = re.match(r'^bytes=(\d*)-(\d*)$', self.headers.get('Range', '').strip())
        path = self.translate_path(self.path)
        if not m or not os.path.isfile(path) or (not m.group(1) and not m.group(2)):
            return False
        size = os.path.getsize(path)
        if m.group(1):
            start = int(m.group(1))
            end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
        else:                                   # bytes=-N：最後 N 個位元組
            start = max(size - int(m.group(2)), 0)
            end = size - 1
        if start >= size or start > end:
            self.send_response(416)
            self.send_header('Content-Range', 'bytes */%d' % size)
            self.end_headers()
            return True
        length = end - start + 1
        self.send_response(206)
        self.send_header('Content-Type', self.guess_type(path))
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Range', 'bytes %d-%d/%d' % (start, end, size))
        self.send_header('Content-Length', str(length))
        self.end_headers()
        with open(path, 'rb') as f:
            f.seek(start)
            while length > 0:
                chunk = f.read(min(64 * 1024, length))
                if not chunk:
                    break
                self.wfile.write(chunk)
                length -= len(chunk)
        return True

    def serve_strategy_js(self):
        try:
            with open(STRATEGY_JS_PATH, 'rb') as f:
                content = f.read()
        except OSError:
            self.send_error(404, 'strategy.js not found')
            return
        self.send_response(200)
        self.send_header('Content-Type', 'text/javascript')
        self.send_header('Content-Length', str(len(content)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(content)


class QuietThreadingHTTPServer(http.server.ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        # 手機瀏覽器切換/斷開 MJPEG 串流時常常會中途重置連線，這是預期行為，
        # 不用印一整段 traceback 嚇人，其他非預期的錯誤還是照樣印出來。
        exc_type = sys.exc_info()[0]
        if exc_type in (ConnectionResetError, BrokenPipeError):
            return
        super().handle_error(request, client_address)


if __name__ == '__main__':
    server = QuietThreadingHTTPServer(('0.0.0.0', 9999), Handler)
    server.serve_forever()
