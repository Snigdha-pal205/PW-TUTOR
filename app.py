"""Local PW Tutor studio, with native browser media previews."""
import argparse
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import time
from threading import Lock, Thread, Timer
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, quote
import webbrowser

from annotate import ROOT
from nvidia_credentials import read_key
from media_details import describe_media
from nvidia_auth import normalize_key, verify_key


class Studio:
    def __init__(self):
        self.lock = Lock()
        self.files = {}
        self.file_metadata = {}
        self.state = dict(running=False, progress=0, stage='Ready when you are', detail='Add a slide and narration to get started.', output=None, error=None)
        self.logs = []

    def register(self, path):
        token = secrets.token_hex(16)
        metadata = describe_media(path)
        with self.lock:
            self.files[token] = Path(path)
            self.file_metadata[token] = metadata
        return dict(token=token, name=Path(path).name, url='/media/' + token, **metadata)

    def snapshot(self):
        with self.lock:
            return dict(self.state, logs=self.logs[-40:], revision=os.environ.get('K_REVISION','local'))

    def clear(self):
        with self.lock:
            if self.state['running']:
                raise ValueError('Let the current generation finish before clearing the lesson.')
            self.state=dict(running=False,progress=0,stage='Ready when you are',detail='Add a slide and narration to get started.',output=None,error=None)
            self.logs=[]

    def generate(self, data):
        with self.lock:
            if self.state['running']:
                raise ValueError('A lesson is already being generated.')
            image, audio = self.files.get(data.get('slide')), self.files.get(data.get('audio'))
            if not image or not audio:
                raise ValueError('Add both a slide and audio first.')
            key = os.environ.get('NVIDIA_API_KEY', '').strip() or read_key()
            if not key:
                raise ValueError('The configured NVIDIA API key is unavailable. Configure NVIDIA_API_KEY and restart the studio.')
            key = normalize_key(key)
            model = next((ROOT / '.models' / name for name in ('ggml-small.bin', 'ggml-base.bin', 'ggml-base.en.bin') if (ROOT / '.models' / name).is_file()), None)
            if model is None:
                raise ValueError('Whisper model is missing. Follow the setup steps in README.md.')
            self.state.update(running=True, progress=2, stage='Preparing your lesson', detail='Starting the local lesson pipeline.', output=None, error=None, inputs={
                'slide':dict(token=data['slide'],name=image.name,url='/media/'+data['slide'],**self.file_metadata.get(data['slide'],{})),
                'audio':dict(token=data['audio'],name=audio.name,url='/media/'+data['audio'],**self.file_metadata.get(data['audio'],{}))})
            self.logs = []
        output = ROOT / 'output' / f'{image.stem}-lesson-{secrets.token_hex(3)}.mp4'
        output.parent.mkdir(exist_ok=True)
        Thread(target=self.run, args=(image, audio, output, model, key), daemon=True).start()

    def run(self, image, audio, output, model, key):
        command = ['/usr/bin/nice', '-n', '10', sys.executable, '-u', str(ROOT / 'annotate.py'), str(image), str(audio), str(output), '--model', str(model), '--planner', 'nvidia', '--nvidia-key-stdin']
        env = os.environ.copy()
        env.pop('NVIDIA_API_KEY', None)
        stages = {'[1/4]': (10, 'Reading your slide', 'Finding the question and given values.'), '[2/4]': (25, 'Listening to the narration', 'Preparing the timestamped transcript.'), '[3/4]': (50, 'Building the lesson', 'Preparing the diagram, solution and voice timing.'), '[4/4]': (65, 'Rendering your video', 'Combining the slide, writing, pointer and narration.')}
        try:
            with self.lock:
                self.state.update(progress=3,stage='Checking NVIDIA connection',detail='Verifying the server credential before processing your files.')
            began=time.monotonic()
            verify_key(key)
            with self.lock:
                self.logs.append(f'NVIDIA connection verified in {time.monotonic()-began:.1f}s')
            with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', env=env, cwd=ROOT) as proc:
                proc.stdin.write(key + '\n')
                proc.stdin.close()
                key = None
                for line in proc.stdout:
                    line = line.strip()
                    with self.lock:
                        self.logs.append(line)
                        for prefix, (percent, title, detail) in stages.items():
                            if line.startswith(prefix):
                                self.state.update(progress=percent, stage=title, detail=detail)
                        match = re.search(r'Rendered\s+(\d+) / (\d+)s', line)
                        if match:
                            done, total = map(int, match.groups())
                            self.state.update(progress=65 + min(34, 34 * done / max(1, total)), detail=f'Rendered {done} of {total} seconds.')
                code = proc.wait()
            if code or not output.is_file():
                raise RuntimeError(next((line for line in reversed(self.logs) if 'failed:' in line.lower() or 'error:' in line.lower()), 'Generation did not finish. Expand technical details for the log.'))
            media = self.register(output)
            with self.lock:
                self.state.update(running=False, progress=100, stage='Your lesson is ready', detail='Play it here or download the video.', output=media)
        except Exception as error:
            with self.lock:
                self.state.update(running=False, stage='Generation stopped', detail=str(error), error=str(error))


class Handler(BaseHTTPRequestHandler):
    @property
    def studio(self):
        return self.server.studio

    def valid_request(self):
        return self.headers.get('Origin') == 'http://' + self.headers.get('Host', '') and self.headers.get('X-PW-Studio') == '1'

    def log_message(self, *args):
        pass

    def respond(self, data, status=200):
        payload = json.dumps(data).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        route = urlparse(self.path).path
        if route == '/api/state':
            return self.respond(self.studio.snapshot())
        if route == '/':
            return self.send_file(ROOT / 'ui' / 'index.html', 'text/html; charset=utf-8')
        if route.startswith('/assets/'):
            import mimetypes
            asset=(ROOT / 'ui' / route.lstrip('/')).resolve()
            assets=(ROOT / 'ui' / 'assets').resolve()
            if asset.is_relative_to(assets) and asset.is_file():
                return self.send_file(asset,mimetypes.guess_type(asset.name)[0] or 'application/octet-stream')
        if route.startswith('/media/'):
            token = route.split('/')[-1]
            path = self.studio.files.get(token)
            if path and path.is_file():
                import mimetypes
                return self.send_file(path, mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
        self.send_error(404)

    def send_file(self, path, content_type):
        size = path.stat().st_size
        start, end = 0, size - 1
        ranged = self.headers.get('Range')
        if ranged:
            match = re.fullmatch(r'bytes=(\d*)-(\d*)', ranged)
            if not match or not any(match.groups()):
                return self.send_error(416)
            a, b = match.groups()
            if a:
                start, end = int(a), min(size - 1, int(b)) if b else size - 1
            else:
                start = max(0, size - int(b))
            if start > end or start >= size:
                return self.send_error(416)
        self.send_response(206 if ranged else 200)
        self.send_header('Content-Type', content_type)
        if parse_qs(urlparse(self.path).query).get('download') == ['1']:
            self.send_header('Content-Disposition', "attachment; filename*=UTF-8''" + quote(path.name))
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Length', str(end - start + 1))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        if ranged:
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        self.end_headers()
        try:
            with path.open('rb') as stream:
                stream.seek(start)
                remaining = end - start + 1
                while remaining:
                    chunk = stream.read(min(256 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        # Mutating endpoints are available only to this studio's own page.
        if not self.valid_request():
            return self.respond({'error': 'Invalid studio request.'}, 403)
        route = urlparse(self.path)
        try:
            length = int(self.headers.get('Content-Length', 0))
            limit=getattr(self.server,'max_upload_bytes',300*1024*1024)
            if length < 0 or length > limit:
                return self.respond({'error': f'Choose a file smaller than {limit//(1024*1024)} MB.'}, 413)
            if route.path == '/api/upload':
                name = Path(parse_qs(route.query).get('name', ['file'])[0]).name
                suffix = Path(name).suffix.lower()
                kind = parse_qs(route.query).get('kind', [''])[0]
                if kind == 'slide' and suffix not in ('.png', '.jpg', '.jpeg', '.webp'):
                    raise ValueError('Choose a PNG, JPG or WebP slide.')
                if kind == 'audio' and suffix not in ('.mp3', '.wav', '.m4a', '.aac', '.ogg', '.flac', '.mpeg'):
                    raise ValueError('Choose an audio file for the narration.')
                if suffix not in ('.png', '.jpg', '.jpeg', '.webp', '.mp3', '.wav', '.m4a', '.aac', '.ogg', '.flac', '.mpeg'):
                    raise ValueError('Choose an image or audio file.')
                folder = ROOT / '.models' / 'cache' / 'studio-uploads' / secrets.token_hex(12)
                folder.mkdir(parents=True)
                path = folder / name
                with path.open('wb') as stream:
                    remaining = length
                    while remaining:
                        chunk = self.rfile.read(min(1024 * 1024, remaining))
                        if not chunk:
                            raise ValueError('Upload was interrupted.')
                        stream.write(chunk)
                        remaining -= len(chunk)
                return self.respond(self.studio.register(path))
            if length > 32 * 1024:
                raise ValueError('Request is too large.')
            data = json.loads(self.rfile.read(length) or b'{}')
            if route.path == '/api/sample':
                return self.respond(dict(slide=self.studio.register(ROOT / 'inputs' / 'question.png'), audio=self.studio.register(ROOT / 'inputs' / 'narration.mp3')))
            if route.path == '/api/reset':
                self.studio.clear()
                return self.respond({'ok':True})
            if route.path == '/api/generate':
                self.studio.generate(data)
                return self.respond({'ok': True})
            self.send_error(404)
        except (ValueError, OSError) as error:
            self.respond({'error': str(error)}, 400)


def create_server(port=0):
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.studio = Studio()
    return server


def main():
    parser = argparse.ArgumentParser(description='PW Tutor local lesson studio')
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    server = create_server(args.port)
    url = f'http://127.0.0.1:{server.server_port}'
    print(f'PW Tutor: {url}', flush=True)
    if not args.no_browser:
        Timer(.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
