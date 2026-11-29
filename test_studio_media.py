"""Media details and non-destructive workspace reset behavior."""
import json
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from urllib.request import Request,urlopen
from urllib.error import HTTPError
import wave
from PIL import Image
from app import Studio,create_server
from media_details import describe_media


class StudioMediaTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.folder=Path(self.temp.name)
        self.slide=self.folder/'slide.png';Image.new('RGB',(641,359),'white').save(self.slide)
    def tearDown(self):self.temp.cleanup()
    def test_image_details_are_actual_file_bytes_and_pixel_dimensions(self):
        details=describe_media(self.slide)
        self.assertEqual(details['size_bytes'],self.slide.stat().st_size)
        self.assertEqual((details['width'],details['height']),(641,359))
        self.assertEqual(details['format'],'PNG')
    def test_audio_duration_is_read_from_the_file(self):
        audio=self.folder/'voice.wav'
        with wave.open(str(audio),'wb') as stream:
            stream.setnchannels(1);stream.setsampwidth(2);stream.setframerate(16000);stream.writeframes(b'\0\0'*2000)
        details=describe_media(audio)
        self.assertAlmostEqual(details['duration_seconds'],.125,places=3)
        self.assertEqual(details['size_bytes'],audio.stat().st_size)
    def test_clear_keeps_registered_files_and_saved_video(self):
        studio=Studio();descriptor=studio.register(self.slide)
        studio.state.update(progress=100,output=descriptor,inputs={'slide':descriptor});studio.logs=['Finished']
        studio.clear();state=studio.snapshot()
        self.assertIsNone(state['output']);self.assertEqual(state['logs'],[]);self.assertEqual(state['progress'],0)
        self.assertTrue(self.slide.exists());self.assertEqual(studio.files[descriptor['token']],self.slide)
    def test_clear_does_not_interrupt_a_running_generation(self):
        studio=Studio();studio.state['running']=True
        with self.assertRaisesRegex(ValueError,'finish'):studio.clear()
        self.assertTrue(studio.state['running'])
    def test_reset_endpoint_clears_state_but_media_remains_accessible(self):
        server=create_server();thread=Thread(target=server.serve_forever,daemon=True);thread.start()
        base=f'http://127.0.0.1:{server.server_port}'
        try:
            descriptor=server.studio.register(self.slide);server.studio.state['output']=descriptor
            request=Request(base+'/api/reset',data=b'{}',headers={'Origin':base,'X-PW-Studio':'1','Content-Type':'application/json'})
            self.assertEqual(json.load(urlopen(request)),{'ok':True})
            self.assertIsNone(json.load(urlopen(base+'/api/state'))['output'])
            self.assertEqual(urlopen(base+descriptor['url']).read(),self.slide.read_bytes())
        finally:server.shutdown();server.server_close()


if __name__=='__main__':unittest.main()
