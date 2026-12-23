from http.server import BaseHTTPRequestHandler, HTTPServer
import json, time
class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers.get('Content-Length', '0'))
        body = self.rfile.read(n)
        try:
            req = json.loads(body)
        except Exception:
            req = {}
        payload = {"choices": [{"message": {"content": json.dumps(
            {"target": "一致", "obstacle": "可见", "reason": "mock persistent false positive"})},
            "finish_reason": "stop"}]}
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        with open('/tmp/mock_deepseek_requests.log', 'a') as f:
            f.write(json.dumps({"t": time.time()}) + "\n")
    def log_message(self, *args):
        pass
HTTPServer(('127.0.0.1', 8765), Handler).serve_forever()
