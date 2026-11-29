"""Runtime fetch of the gated Cohere Transcribe weights for the TRIAL image (Dockerfile.cohere).

RunPod's GitHub build documents no build secret (sermount-web docs/bake-off-cohere-probe-brief.md,
V3), so the weights are NOT baked in: the handler calls fetch() on the first transcribe job a worker
runs, never on a refused job (the free tag check). The read-only token comes from the endpoint's
environment variable HF_TOKEN only: never an argument, never a file, never logged. Trial only; a
production image needs another route (not decided).

Only the files the native transformers classes read are fetched, at the pinned revision. The
repo's own Python files (configuration/modeling/processing/tokenization_cohere_asr.py) are never
downloaded, so no remote code can run even by mistake.
"""

import os

REPO_ID = "CohereLabs/cohere-transcribe-03-2026"
# The head read 2026-11-29 (the model card's citation names d96e814882d88c982f39018cbf1d7d930c7722d0;
# model.safetensors is byte-identical at both, lfs sha256 below).
REVISION = "d552dadc2922ba6f6c1f994f8db904d52dcaf942"  # pragma: allowlist secret (git commit id)
# Recorded, not checked on each fetch: the file comes from a revision-pinned repo and its size is checked;
# hashing 4.13 GB would add several seconds (unmeasured) to every cold start of this trial image.
WEIGHTS_SHA256 = "987bd3e141c7bfdb5a78f5db11397ee7737308357e6cc0a3f36a4979b158137a"  # pragma: allowlist secret (public file hash)
WEIGHTS_SIZE = 4131862976
FILES = (
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors",
)
CACHE_DIR = os.environ.get("COHERE_CACHE_DIR", os.path.join(os.environ.get("MODEL_DIR", "/models"), "hf"))


class WeightsError(Exception):
    """The weights could not be fetched (no token, refused, or a size mismatch)."""


def fetch(cache_dir=CACHE_DIR):
    """Download (or reuse) the pinned snapshot and return its local directory. Raises WeightsError
    with a message that never contains the token."""
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise WeightsError("HF_TOKEN is not set on this endpoint")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from huggingface_hub import snapshot_download

    try:
        path = snapshot_download(REPO_ID, revision=REVISION, cache_dir=cache_dir, token=token,
                                 allow_patterns=list(FILES))
    except Exception as exc:  # the message may carry a URL, never the token; keep only the type
        raise WeightsError(f"snapshot_download failed: {type(exc).__name__}") from None
    weights = os.path.join(path, "model.safetensors")
    if not os.path.exists(weights) or os.path.getsize(weights) != WEIGHTS_SIZE:
        raise WeightsError("model.safetensors missing or the wrong size")
    return path
