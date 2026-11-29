"""Single-service deployment contracts, without external inference calls."""
import json,os
from threading import Thread
from unittest import TestCase,main
from unittest.mock import patch
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from cloud_app import create_cloud_server

class CloudTests(TestCase):
    def setUp(self):
        self.env=patch.dict(os.environ,{'PW_ACCESS_PASSWORD':'test-password-12345'});self.env.start()
        self.server=create_cloud_server(0,'127.0.0.1');Thread(target=self.server.serve_forever,daemon=True).start()
        self.base=f'http://127.0.0.1:{self.server.server_port}'
    def tearDown(self):self.server.shutdown();self.server.server_close();self.env.stop()
    def request(self,path,body=None,token=None,origin=None):
        headers={'Origin':origin or self.base,'X-PW-Studio':'1','Content-Type':'application/json'}
        if token:headers['Authorization']='Bearer '+token
        return urlopen(Request(self.base+path,data=json.dumps(body).encode() if body is not None else None,headers=headers))
    def test_complete_app_serves_ui_and_connects_same_origin_session(self):
        html=urlopen(self.base).read().decode();self.assertIn('/connection.js',html);self.assertIn('30 MB',html)
        self.assertEqual(urlopen(self.base+'/assets/InterVariable.woff2').status,200)
        session=json.load(self.request('/api/session',{'password':'test-password-12345'}))
        self.assertEqual(session['worker_url'],'')
        sample=json.load(self.request('/api/sample',{},session['token']))
        self.assertGreater(sample['audio']['size_bytes'],0)
        self.assertEqual(urlopen(self.base+sample['slide']['url']).status,200)
    def test_password_and_origin_required(self):
        for password,origin,code in [('wrong',self.base,401),('test-password-12345','https://evil.example',403)]:
            with self.assertRaises(HTTPError) as e:self.request('/api/session',{'password':password},origin=origin)
            self.assertEqual(e.exception.code,code);e.exception.close()
    def test_public_mode_opens_without_a_password(self):
        with patch.dict(os.environ,{'PW_PUBLIC_ACCESS':'1','PW_ACCESS_PASSWORD':''}):
            public=create_cloud_server(0,'127.0.0.1')
        Thread(target=public.serve_forever,daemon=True).start()
        base=f'http://127.0.0.1:{public.server_port}'
        try:
            request=Request(base+'/api/session',data=b'{"password":""}',headers={'Origin':base,'X-PW-Studio':'1','Content-Type':'application/json'})
            self.assertIn('token',json.load(urlopen(request)))
        finally:public.shutdown();public.server_close()
    def test_external_worker_broker_is_disabled(self):
        with self.assertRaises(HTTPError) as e:self.request('/api/sessions',{})
        self.assertEqual(e.exception.code,404);e.exception.close()

if __name__=='__main__':main()
