"""Single-origin PW Tutor: UI, password broker and render worker in one service."""
import hmac
import json
import os
from pathlib import Path
import secrets
from http.server import ThreadingHTTPServer
from urllib.parse import urlparse
from app import Handler
from web_worker import WorkerHandler,Sessions
ROOT=Path(__file__).resolve().parent

class CloudHandler(WorkerHandler):
    def valid_request(self):
        origin=urlparse(self.headers.get('Origin',''))
        return origin.scheme in ('http','https') and origin.netloc==self.headers.get('Host') and self.headers.get('X-PW-Studio')=='1'

    def do_GET(self):
        route=urlparse(self.path).path
        if route=='/':
            html=(ROOT/'ui/index.html').read_text().replace('</head>','<script>globalThis.PW_MAX_UPLOAD_BYTES=30*1024*1024;</script><script src="/connection.js"></script></head>').replace('300 MB','30 MB')
            payload=html.encode();self.send_response(200)
            self.send_header('Content-Type','text/html; charset=utf-8');self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
            return
        if route=='/connection.js':return self.send_file(ROOT/'web/connection.js','text/javascript; charset=utf-8')
        if route.startswith('/assets/'):return Handler.do_GET(self)
        return super().do_GET()

    def do_POST(self):
        route=urlparse(self.path).path
        if route=='/api/sessions':return self.respond({'error':'Not found.'},404)
        if route!='/api/session':return super().do_POST()
        if not self.valid_request():return self.respond({'error':'Invalid studio request.'},403)
        try:
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<=4096:return self.respond({'error':'Invalid request size.'},400)
            data=json.loads(self.rfile.read(length))
            password=data.get('password','') if isinstance(data,dict) else ''
            if not self.server.public_access and (not isinstance(password,str) or not hmac.compare_digest(password.encode(),self.server.password.encode())):
                return self.respond({'error':'Incorrect workspace password.'},401)
            return self.respond({**self.server.sessions.create(),'worker_url':''})
        except (ValueError,TypeError) as error:return self.respond({'error':str(error)},400)

    def end_headers(self):
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('X-Frame-Options','DENY')
        super().end_headers()

def create_cloud_server(port=8080,host='0.0.0.0'):
    password=os.environ.get('PW_ACCESS_PASSWORD','')
    public_access=os.environ.get('PW_PUBLIC_ACCESS','').lower() in ('1','true','yes')
    if not public_access and len(password)<12:raise ValueError('Set PW_ACCESS_PASSWORD to at least 12 characters, or PW_PUBLIC_ACCESS=1 for direct access.')
    server=ThreadingHTTPServer((host,port),CloudHandler)
    server.password=password;server.public_access=public_access;server.sessions=Sessions();server.origins=set();server.secret=secrets.token_hex(32)
    # Cloud Run HTTP/1 requests are limited to 32 MiB, including overhead.
    server.max_upload_bytes=30*1024*1024
    return server

if __name__=='__main__':
    server=create_cloud_server(int(os.environ.get('PORT','8080')))
    print(f'PW Tutor complete cloud app listening on {server.server_port}',flush=True)
    server.serve_forever()
