"""Small, content-addressed caches for expensive local and hosted pipeline stages."""

import hashlib
import json
import os
from pathlib import Path
import tempfile


ROOT = Path(__file__).resolve().parent / ".models" / "cache"


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def key_for(*values):
    return hashlib.sha256(json.dumps(values, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def read(stage, key):
    try:
        return json.loads((ROOT / stage / (key + ".json")).read_text())
    except (OSError, ValueError):
        return None


def write(stage, key, value):
    directory = ROOT / stage
    pending = None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=directory, suffix=".tmp", delete=False) as stream:
            pending = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False)
        os.replace(pending, directory / (key + ".json"))
    except (OSError, TypeError, ValueError):
        if pending is not None:
            pending.unlink(missing_ok=True)
