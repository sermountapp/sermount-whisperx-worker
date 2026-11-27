"""Build-time only (Dockerfile.nemo): bake both NeMo models into the image so a cold start
never touches the network.

For each engine in handler_nemo.MODELS (the one table of pins): download the .nemo at its
pinned Hub revision, check size and sha256, unpack it into MODEL_DIR/<engine>/ (tarfile
"data" filter), check the members the handler needs are there, then delete the archive.
The handler restores from that directory (SaveRestoreConnector.model_extracted_dir), so a
worker never re-extracts 6.4 GB into its container disk on every cold start.
"""

import hashlib
import os
import shutil
import tarfile
import tempfile

# The runpod/base image sets HF_HUB_ENABLE_HF_TRANSFER=1 but the lock does not carry
# hf_transfer, so huggingface_hub refuses every download (download_models.py, 2026-11-19).
# Off for this script only, before huggingface_hub is imported (it reads the flag at import;
# the import is inside bake() so the shape tests need no huggingface_hub).
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

from handler_nemo import MODEL_DIR, MODELS  # noqa: E402


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def bake(engine, pin, model_dir=MODEL_DIR, download=None):
    if download is None:
        from huggingface_hub import hf_hub_download as download
    out = os.path.join(model_dir, engine)
    with tempfile.TemporaryDirectory(dir=model_dir) as tmp:
        path = download(repo_id=pin["repo"], filename=pin["file"], revision=pin["revision"], local_dir=tmp)
        size = os.path.getsize(path)
        assert size == pin["size"], f"{engine}: size {size} != pinned {pin['size']}"
        got = _sha256(path)
        assert got == pin["sha256"], f"{engine}: sha256 {got} != pinned"
        shutil.rmtree(out, ignore_errors=True)
        os.makedirs(out)
        with tarfile.open(path) as tar:
            tar.extractall(out, filter="data")
    present = set(os.listdir(out))
    missing = [m for m in pin["members"] if m not in present]
    assert not missing, f"{engine}: archive lacks {missing}"
    return out


if __name__ == "__main__":
    os.makedirs(MODEL_DIR, exist_ok=True)
    for name, pin in MODELS.items():
        print("baked:", bake(name, pin), sorted(os.listdir(os.path.join(MODEL_DIR, name))))
