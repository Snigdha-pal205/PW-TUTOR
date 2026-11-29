"""Check runtime prerequisites without printing credentials or making AI calls."""
import importlib.util
import os
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from nvidia_credentials import read_key
checks={name:bool(shutil.which(name)) for name in ('node','ffmpeg','ffprobe','whisper-cli')}
checks['Pillow']=importlib.util.find_spec('PIL') is not None
checks['Whisper weights']=any((ROOT/'.models'/name).is_file() for name in ('ggml-small.bin','ggml-base.bin','ggml-base.en.bin'))
checks['NVIDIA credential']=bool(os.environ.get('NVIDIA_API_KEY') or read_key())
checks['Node dependencies']=(ROOT/'node_modules/@resvg/resvg-js').is_dir()
for name,ok in checks.items():print(f'{"OK" if ok else "MISSING":7} {name}')
sys.exit(0 if all(checks.values()) else 1)
