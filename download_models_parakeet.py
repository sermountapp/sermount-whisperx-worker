"""Build-time only (Dockerfile.parakeet): bake Parakeet into the image so a cold start never
touches the network. No Canary (the production image is Parakeet only).

Downloads handler_parakeet.MODEL (the one pin) at its Hub revision, checks size and sha256,
unpacks it into MODEL_DIR/<engine>/ (tarfile "data" filter), checks the members the handler
needs are there, then deletes the archive. The handler restores from that directory, so a
worker never re-extracts the .nemo on a cold start.
"""

import hashlib
import os
import shutil
import tarfile
import tempfile

# The runpod/base image sets HF_HUB_ENABLE_HF_TRANSFER=1 but the lock does not carry
# hf_transfer, so huggingface_hub would refuse every download. Off for this script only,
# before huggingface_hub is imported (the import is inside bake()).
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

from handler_parakeet import ENGINE, MODEL, MODEL_DIR  # noqa: E402


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def bake(engine=ENGINE, pin=MODEL, model_dir=MODEL_DIR, download=None):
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
    print("baked:", bake(), sorted(os.listdir(os.path.join(MODEL_DIR, ENGINE))))
