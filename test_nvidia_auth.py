"""Credential rejection must occur before CPU-heavy transcription starts."""
from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
import nvidia_auth
from app import Studio

class AuthTests(unittest.TestCase):
    def setUp(self):nvidia_auth._cache.clear()
    def test_normalizes_copied_assignment_and_quotes(self):
        self.assertEqual(nvidia_auth.normalize_key(' NVIDIA_API_KEY="test-key" '),'test-key')
    def test_success_is_cached_without_retaining_plaintext_key(self):
        with patch('nvidia_auth.urlopen',return_value=BytesIO(b'{}')) as request,patch('nvidia_planner.tls_context'):
            nvidia_auth.verify_key('test-key');nvidia_auth.verify_key('test-key')
        self.assertEqual(request.call_count,1)
        self.assertNotIn('test-key',repr(nvidia_auth._cache))
    def test_rejected_key_does_not_launch_transcription(self):
        studio=Studio()
        with patch('app.verify_key',side_effect=RuntimeError('NVIDIA rejected the server API key (HTTP 401).')),patch('app.subprocess.Popen') as process:
            studio.run(Path('slide.png'),Path('audio.mp3'),Path('output/result.mp4'),Path('model.bin'),'invalid')
        process.assert_not_called()
        state=studio.snapshot();self.assertFalse(state['running']);self.assertLess(state['progress'],10)
        self.assertIn('401',state['error'])
    def test_wrong_key_negative_cache_does_not_block_new_key(self):
        failure=HTTPError('https://example.invalid',401,'Unauthorized',{},None)
        with patch('nvidia_auth.urlopen',side_effect=[failure,BytesIO(b'{}')]) as request,patch('nvidia_planner.tls_context'):
            with self.assertRaisesRegex(RuntimeError,'401'):nvidia_auth.verify_key('wrong')
            with self.assertRaisesRegex(RuntimeError,'401'):nvidia_auth.verify_key('wrong')
            nvidia_auth.verify_key('new')
        self.assertEqual(request.call_count,2)

if __name__=='__main__':unittest.main()
