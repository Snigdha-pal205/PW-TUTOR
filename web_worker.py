"""Persistent, bounded render worker for a Vercel-hosted PW Tutor interface."""
import hmac
import os
import secrets
import time
from dataclasses import dataclass
from http.server import ThreadingHTTPServer
from threading import BoundedSemaphore, Lock
from urllib.parse import urlparse
from app import Handler, Studio

TTL = 24 * 60 * 60

@dataclass
class Session:
    studio: Studio
    expires_at: float

class Sessions:
    def __init__(self, limit=20):
        self.items={}
        self.lock=Lock()
        self.limit=limit

    def create(self):
        with self.lock:
            now=time.time()
            self.items={k:v for k,v in self.items.items() if v.expires_at>now or v.studio.snapshot()['running']}
            if len(self.items)>=self.limit:raise ValueError('Worker session capacity reached. Try later.')
            token=secrets.token_hex(32)
            session=Session(CloudStudio(),now+TTL)
            self.items[token]=session
            return {'token':token,'expires_at':session.expires_at}

    def get(self, token):
        with self.lock:
            session=self.items.get(token)
            return session.studio if session and session.expires_at>time.time() else None

    def media(self, token):
        with self.lock:
            for session in self.items.values():
                if session.expires_at>time.time() and token in session.studio.files:
                    return session.studio
        return None

# One CPU-heavy job at a time across all sessions; reject without starting a process.
render_slot=BoundedSemaphore(1)
class CloudStudio(Studio):
    def generate(self,data):
        if not render_slot.acquire(blocking=False):raise ValueError('The worker is rendering another lesson. Try again when it finishes.')
        try:super().generate(data)
        except Exception:
            render_slot.release()
            raise

    def run(self,*args):
        try:super().run(*args)
        finally:render_slot.release()

class WorkerHandler(Handler):
    @property
    def studio(self):return self._studio

    def end_headers(self):
        origin=self.headers.get('Origin','')
        if origin in self.server.origins:
            self.send_header('Access-Control-Allow-Origin',origin)
            self.send_header('Vary','Origin')
            self.send_header('Access-Control-Expose-Headers','Content-Range, Content-Length')
        self.send_header('Cache-Control','no-store')
        super().end_headers()

    def do_OPTIONS(self):
        if self.headers.get('Origin') not in self.server.origins:return self.respond({'error':'Origin not allowed.'},403)
        self.send_response(204)
        self.send_header('Access-Control-Allow-Methods','GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers','Authorization, Content-Type, X-PW-Studio, Range')
        self.send_header('Access-Control-Max-Age','600')
        self.end_headers()

    def valid_request(self):
        return self.headers.get('Origin') in self.server.origins and self.headers.get('X-PW-Studio')=='1'

    def authenticate(self):
        token=self.headers.get('Authorization','').removeprefix('Bearer ')
        self._studio=self.server.sessions.get(token)
        if self._studio is None:
            self.respond({'error':'Session expired. Refresh to reconnect.'},401)
            return False
        return True

    def do_GET(self):
        route=urlparse(self.path).path
        if route=='/health':return self.respond({'ok':True,'service':'pw-tutor-worker'})
        if route.startswith('/media/'):
            self._studio=self.server.sessions.media(route.split('/')[-1])
            if not self._studio:return self.respond({'error':'File unavailable.'},404)
            return super().do_GET()
        if route!='/api/state':return self.respond({'error':'Not found.'},404)
        if self.authenticate():super().do_GET()

    def do_POST(self):
        if urlparse(self.path).path=='/api/sessions':
            token=self.headers.get('Authorization','').removeprefix('Bearer ')
            if not token or not hmac.compare_digest(token,self.server.secret):return self.respond({'error':'Unauthorized.'},401)
            try:return self.respond(self.server.sessions.create(),201)
            except ValueError as error:return self.respond({'error':str(error)},429)
        if self.authenticate():super().do_POST()

def create_worker(port=8000,host='0.0.0.0'):
    secret=os.environ.get('PW_WORKER_SECRET','')
    origins={v.strip().rstrip('/') for v in os.environ.get('PW_ALLOWED_ORIGINS','').split(',') if v.strip()}
    if len(secret)<32:raise ValueError('PW_WORKER_SECRET must have at least 32 characters.')
    if not origins:raise ValueError('Set PW_ALLOWED_ORIGINS to the exact web origin.')
    server=ThreadingHTTPServer((host,port),WorkerHandler)
    server.sessions=Sessions()
    server.secret=secret
    server.origins=origins
    return server

if __name__=='__main__':
    server=create_worker(int(os.environ.get('PORT','8000')))
    print(f'PW Tutor worker listening on {server.server_port}',flush=True)
    server.serve_forever()
