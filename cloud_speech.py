"""CPU inference for the cloud, with word times in the existing lesson format."""
import os
from pathlib import Path


def word_document(segments):
    entries = []
    for segment in segments:
        tokens = [dict(text=word.word,
                       offsets={'from': round(word.start * 1000), 'to': round(word.end * 1000)},
                       p=word.probability) for word in (segment.words or [])]
        if not tokens:
            continue
        entries.append(dict(text=segment.text, tokens=tokens,
                            offsets={'from': tokens[0]['offsets']['from'],
                                     'to': tokens[-1]['offsets']['to']}))
    return {'transcription': entries}


def transcribe(audio, threads):
    from faster_whisper import WhisperModel
    model_path = Path(os.environ.get('PW_CPU_SPEECH_MODEL', '.models/faster-whisper-small'))
    if not (model_path / 'model.bin').is_file():
        raise RuntimeError('The cloud speech model is missing from the image. Rebuild the cloud container.')
    model = WhisperModel(str(model_path), device='cpu', compute_type='int8',
                         cpu_threads=threads, num_workers=1, local_files_only=True)
    segments, info = model.transcribe(str(audio), beam_size=5, word_timestamps=True)
    # Consume the lazy decoder while the model is alive; never synthesize times.
    document = word_document(segments)
    document['language'] = info.language
    return document
