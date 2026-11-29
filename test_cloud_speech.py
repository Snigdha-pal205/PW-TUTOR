from types import SimpleNamespace as Obj
import unittest
from cloud_speech import word_document

class CloudSpeechTests(unittest.TestCase):
    def test_word_times_and_confidence_survive_conversion(self):
        segment = Obj(text=' A four', words=[Obj(word=' A',start=1.25,end=1.5,probability=.95),Obj(word=' four',start=1.6,end=2.1,probability=.9)])
        document=word_document(iter([segment,Obj(text='',words=None)]))
        from annotate import Narration
        self.assertEqual(list(Narration(document).mentions('four')),[1.6])
        self.assertEqual(document['transcription'][0]['offsets'],{'from':1250,'to':2100})
        self.assertEqual(document['transcription'][0]['tokens'][1]['p'],.9)
    def test_media_children_cannot_read_credentials_from_stdin(self):
        import subprocess
        from unittest.mock import patch
        import annotate
        with patch('annotate.subprocess.run') as run:
            annotate.run('ffmpeg','-version')
        self.assertEqual(run.call_args.kwargs['stdin'],subprocess.DEVNULL)
