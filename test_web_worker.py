"""HTTP contracts for hosted session isolation, CORS and playback ranges."""
import json
import os
from pathlib import Path
from threading import Thread
from unittest import TestCase, main
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import time
from web_worker import create_worker, Sessions

class WorkerTests(TestCase):
    def setUp(self):
        self.env=patch.dict(os.environ,{'PW_WORKER_SECRET':'s'*64,'PW_ALLOWED_ORIGINS':'https://studio.example'})
        self.env.start();self.server=create_worker(0,'127.0.0.1')
        Thread(target=self.server.serve_forever,daemon=True).start()
        self.base=f'http://127.0.0.1:{self.server.server_port}'
    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.env.stop()
    def request(self,path,token=None,body=None,origin='https://studio.example',method=None,headers=None):
        h={'Origin':origin,'X-PW-Studio':'1',**(headers or {})}
        if token:h['Authorization']='Bearer '+token
        req=Request(self.base+path,data=json.dumps(body).encode() if body is not None else None,headers=h,method=method)
        return urlopen(req)
    def session(self):return json.load(self.request('/api/sessions','s'*64,{}))['token']
    def test_sessions_isolate_state_and_upload_tokens(self):
        a,b=self.session(),self.session()
        sample=json.load(self.request('/api/sample',a,{}))
        self.assertIn(sample['slide']['token'],self.server.sessions.get(a).files)
        self.assertNotIn(sample['slide']['token'],self.server.sessions.get(b).files)
        with self.assertRaises(HTTPError) as e:self.request('/api/generate',b,{'slide':sample['slide']['token'],'audio':sample['audio']['token']})
        self.assertEqual(e.exception.code,400)
    def test_missing_and_expired_session_fail(self):
        with self.assertRaises(HTTPError) as e:self.request('/api/state')
        self.assertEqual(e.exception.code,401)
        token=self.session();self.server.sessions.items[token].expires_at=time.time()-1
        with self.assertRaises(HTTPError):self.request('/api/state',token)
    def test_cors_preflight_rejects_unlisted_origins(self):
        response=self.request('/api/upload',method='OPTIONS')
        self.assertEqual(response.headers['Access-Control-Allow-Origin'],'https://studio.example')
        with self.assertRaises(HTTPError) as e:self.request('/api/upload',method='OPTIONS',origin='https://evil.example')
        self.assertEqual(e.exception.code,403)
    def test_media_supports_ranges_without_worker_secret(self):
        token=self.session();sample=json.load(self.request('/api/sample',token,{}))
        response=self.request(sample['audio']['url'],headers={'Range':'bytes=0-15'})
        self.assertEqual(response.status,206);self.assertEqual(len(response.read()),16)
        self.assertIn('bytes 0-15/',response.headers['Content-Range'])
        attachment=self.request(sample['audio']['url']+'?download=1')
        self.assertTrue(attachment.headers['Content-Disposition'].startswith('attachment;'))
        attachment.close()
    def test_capacity_is_bounded(self):
        sessions=Sessions(limit=1);sessions.create()
        with self.assertRaisesRegex(ValueError,'capacity'):sessions.create()
        for session in sessions.items.values():session.expires_at=0
        self.assertIn('token',sessions.create())

if __name__=='__main__':main()
