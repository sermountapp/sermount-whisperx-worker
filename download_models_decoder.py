"""Build-time only (Dockerfile.decoder): bake OpenAI's original large-v2.pt so a cold start never
touches the network. Nothing else: no faster-whisper directories, no aligner models.

Fetched by URL from OpenAI's CDN (the URL in openai-whisper 20250625's _MODELS table, whose path
segment IS the sha256), size and sha256 checked, written to handler_decoder.MODEL_PATH.
"""

import hashlib
import os
import urllib.request

from handler_decoder import MODEL, MODEL_PATH


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def bake(pin=MODEL, path=MODEL_PATH, opener=urllib.request.urlopen):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    partial = path + ".partial"
    with opener(pin["url"], timeout=60) as resp, open(partial, "wb") as fh:
        for block in iter(lambda: resp.read(8 * 1024 * 1024), b""):
            fh.write(block)
    size = os.path.getsize(partial)
    try:
        assert size == pin["size"], f"large-v2.pt size {size} != pinned {pin['size']}"
        got = _sha256(partial)
        assert got == pin["sha256"], f"large-v2.pt sha256 {got} != pinned"
    except AssertionError:
        os.remove(partial)
        raise
    os.replace(partial, path)
    return path


if __name__ == "__main__":
    print("baked:", bake(), os.path.getsize(MODEL_PATH))
