"""RunPod serverless handler for the TRIAL Cohere Transcribe image (Dockerfile.cohere): the probe of a
faster pass two (sermount-web docs/bake-off-cohere-probe-brief.md, Part 1). Not a production image.

One job shape, nothing tunable:

    {"audio_url": "https://...", "language": "en"}

An `options` key, whatever it holds, is refused (reason "options") before any download, weight fetch
or model load, so a refused job is the free tag check; any other key is refused (reason "input").

The model: CohereLabs/cohere-transcribe-03-2026 at a pinned revision, through transformers' NATIVE
cohere_asr classes (5.24.1; trust_remote_code is never set and the repo's own .py files are never
fetched). Weights are fetched at runtime on the first transcribe job (download_models_cohere.py).
The setting is the model as shipped: the processor's own prompt (punctuation on; it hard-codes
no inverse text normalisation, no timestamps, no diarization), the hub's generation_config.json
(greedy; it sets no length, so max_new_tokens is the model card's 256, or the hub's own length if
a later revision sets one).

Long audio: the feature extractor's OWN split (35 s pieces cut at the quietest 0.1 s in the last
5 s, no overlap), fed in fixed batches of BATCH_SIZE pieces; each piece's start and end come from
the split's own lengths. A piece whose generation ended on the length limit instead of the end
token is listed in `truncated_chunks`; the caller treats any as a failed run.

Output adds `gpu_name` (from torch) and `versions.cuda_arch` (torch's compiled architecture list).

Privacy: the audio lives in a temp dir deleted in a `finally`; nothing here logs text, the URL or
the token.
"""

import json
import logging
import os
import shutil
import subprocess
import tempfile
import time

import requests

IMAGE_TAG = "cohere-trial-v0.1.0"  # bump with every change to this image; see README "Trial Cohere Transcribe image"

ENGINE = "cohere-transcribe"
SUPPORTED_LANGUAGES = {"en"}
ALLOWED_KEYS = {"audio_url", "language"}
BATCH_SIZE = 16          # pieces per generate() call; one value, set from the first GPU job's peak memory
CARD_MAX_NEW_TOKENS = 256  # every generate() example on the model card passes this

SAMPLE_RATE = 16000
MAX_AUDIO_BYTES = 1024 * 1024 * 1024
DOWNLOAD_TIMEOUT = (10, 120)  # connect, read (seconds between bytes)
DOWNLOAD_CHUNK = 1024 * 1024

# urllib3 (under requests and huggingface_hub) logs full request paths at DEBUG, and a signed URL's
# path carries its token. Pinned at WARNING whatever the root level is.
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)

log = logging.getLogger("cohere")
if not log.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s cohere %(message)s"))
    log.addHandler(_h)
log.setLevel(logging.INFO)
log.propagate = False

_LOADED = {}  # model, processor, device, dtype, generation settings, load timings; once per worker


class TranscribeError(Exception):
    """Expected failure; `reason` is the one-word code returned to the caller."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _failure(reason, started):
    return {
        "transcribed": False,
        "reason": reason,
        "engine": ENGINE,
        "text": "",
        "chunks": [],
        "image_tag": IMAGE_TAG,
        "exec_ms": int((time.monotonic() - started) * 1000),
    }


def validate_input(job_input):
    """Return (audio_url, language) or raise TranscribeError. Runs before anything else."""
    if not isinstance(job_input, dict):
        raise TranscribeError("input")
    if "options" in job_input:
        raise TranscribeError("options")
    if set(job_input) - ALLOWED_KEYS:
        raise TranscribeError("input")
    audio_url = job_input.get("audio_url")
    if not isinstance(audio_url, str) or not audio_url.startswith(("https://", "http://")):
        raise TranscribeError("input")
    language = job_input.get("language")
    if not isinstance(language, str):
        raise TranscribeError("input")
    if language.lower() not in SUPPORTED_LANGUAGES:
        raise TranscribeError("language")
    return audio_url, language.lower()


def _download(url, dest):
    """handler.py's _download, line for line, with this module's error type."""
    try:
        with requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT) as resp:
            if resp.status_code != 200:
                raise TranscribeError("download")
            total = 0
            with open(dest, "wb") as fh:
                for chunk in resp.iter_content(DOWNLOAD_CHUNK):
                    total += len(chunk)
                    if total > MAX_AUDIO_BYTES:
                        raise TranscribeError("download")
                    fh.write(chunk)
    except requests.RequestException:
        raise TranscribeError("download")
    if total == 0:
        raise TranscribeError("download")
    return total


def _load_audio(path):
    """16 kHz mono float32 through ffmpeg (from the base image), the command openai-whisper's
    load_audio runs. Any failure is reason "audio"."""
    import numpy as np

    cmd = ["ffmpeg", "-nostdin", "-threads", "0", "-i", path, "-f", "s16le", "-ac", "1",
           "-acodec", "pcm_s16le", "-ar", str(SAMPLE_RATE), "-"]
    try:
        out = subprocess.run(cmd, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        raise TranscribeError("audio")
    return np.frombuffer(out, np.int16).flatten().astype(np.float32) / 32768.0


def generation_length(snapshot_dir):
    """(kwargs for generate(), source label). The hub's generation_config.json is used untouched when
    it sets a length; when it sets none, max_new_tokens is the card's 256 (the library would
    otherwise stop at 20 new tokens without a warning)."""
    with open(os.path.join(snapshot_dir, "generation_config.json")) as fh:
        hub = json.load(fh)
    if "max_new_tokens" in hub or "max_length" in hub:
        return {}, "generation_config.json"
    return {"max_new_tokens": CARD_MAX_NEW_TOKENS}, "model card (generation_config.json sets no length)"


def _get_model():
    """Fetch the pinned weights (first job only) and load the native classes once per worker."""
    if "model" not in _LOADED:
        import torch
        from transformers import AutoProcessor, CohereAsrForConditionalGeneration

        import download_models_cohere as dl

        t0 = time.monotonic()
        try:
            snapshot = dl.fetch()
        except dl.WeightsError as exc:
            log.warning("weights not fetched: %s", exc)
            raise TranscribeError("weights")
        fetch_ms = int((time.monotonic() - t0) * 1000)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        t1 = time.monotonic()
        processor = AutoProcessor.from_pretrained(snapshot, trust_remote_code=False)
        model = CohereAsrForConditionalGeneration.from_pretrained(snapshot, trust_remote_code=False, dtype=dtype)
        model.to(device).eval()
        gen_kwargs, gen_source = generation_length(snapshot)
        _LOADED.update(model=model, processor=processor, device=device, dtype=str(dtype).replace("torch.", ""),
                       gen_kwargs=gen_kwargs, gen_source=gen_source, fetch_ms=fetch_ms,
                       load_ms=int((time.monotonic() - t1) * 1000))
    return _LOADED["model"], _LOADED["processor"]


def split_pieces(feature_extractor, audio):
    """The feature extractor's own split of one file: [(start_sample, end_sample)], contiguous.
    At or under max_audio_clip_s - overlap_chunk_second the file is one piece, exactly as the
    extractor's fast path; above it, its _split_audio_chunks_energy, whose pieces abut, so each
    piece's start is the sum of the lengths before it."""
    import torch

    n = len(audio)
    threshold = max(0.0, feature_extractor.max_audio_clip_s - feature_extractor.overlap_chunk_second)
    if n / feature_extractor.sampling_rate <= threshold:
        return [(0, n)]
    pieces = feature_extractor._split_audio_chunks_energy(torch.from_numpy(audio).to(torch.float32))
    bounds, start = [], 0
    for p in pieces:
        bounds.append((start, start + p.shape[0]))
        start += p.shape[0]
    if start != n:
        raise TranscribeError("split")
    return bounds


def ended_on_limit(new_tokens, eos_token_id):
    """True when a piece's generated tokens contain no end token: it stopped on the length limit.
    eos_token_id may be one id or a list of ids (generation_config allows both)."""
    eos = set(eos_token_id) if isinstance(eos_token_id, (list, tuple, set)) else {eos_token_id}
    return not eos.intersection(new_tokens)


def transcribe(audio, language):
    import torch

    model, processor = _get_model()
    device = _LOADED["device"]
    fe = processor.feature_extractor
    bounds = split_pieces(fe, audio)
    eos = model.generation_config.eos_token_id
    texts, truncated = [], []
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    for b0 in range(0, len(bounds), BATCH_SIZE):
        batch = bounds[b0:b0 + BATCH_SIZE]
        inputs = processor(audio=[audio[s:e] for s, e in batch], language=language, sampling_rate=SAMPLE_RATE,
                           return_tensors="pt")
        inputs.pop("audio_chunk_index", None)
        inputs = {k: (v.to(device, dtype=_LOADED["model"].dtype) if k == "input_features" else v.to(device))
                  for k, v in inputs.items()}
        prompt_len = inputs["decoder_input_ids"].shape[1]
        with torch.inference_mode():
            out = model.generate(**inputs, **_LOADED["gen_kwargs"])
        if len(out) != len(batch):  # one row per piece, or texts and times would silently misalign
            raise TranscribeError("split")
        for i, seq in enumerate(out):
            new = seq[prompt_len:].tolist()
            if ended_on_limit(new, eos):
                truncated.append(b0 + i)
            texts.append(processor.tokenizer.decode(new, skip_special_tokens=True))
    transcribe_ms = int((time.monotonic() - t0) * 1000)
    text = processor._reassemble_chunk_texts(texts, [(0, i) for i in range(len(texts))], " ")[0] if texts else ""
    chunks = [{"index": i, "start": round(s / SAMPLE_RATE, 3), "end": round(e / SAMPLE_RATE, 3), "text": t.strip()}
              for i, ((s, e), t) in enumerate(zip(bounds, texts))]
    peak = int(torch.cuda.max_memory_allocated() / (1024 * 1024)) if device == "cuda" else None
    settings = {"path": "transformers native cohere_asr", "trust_remote_code": False, "device": device,
                "dtype": _LOADED["dtype"], "batch_size": BATCH_SIZE, "punctuation": True,
                "prompt": "pnc, noitn, notimestamp, nodiarize (processor default)",
                "decoding": "greedy (generation_config.json: no beams, no sampling, no repetition setting)",
                **{k: v for k, v in _LOADED["gen_kwargs"].items()}, "length_source": _LOADED["gen_source"],
                "max_audio_clip_s": fe.max_audio_clip_s, "overlap_chunk_second": fe.overlap_chunk_second,
                "split": "feature extractor's own (quietest 0.1 s in the last 5 s of each 35 s piece)",
                "weights_fetch_ms": _LOADED["fetch_ms"], "model_load_ms": _LOADED["load_ms"]}
    return text, chunks, truncated, settings, transcribe_ms, peak


def _versions():
    """Package versions plus the CUDA build and the architectures torch was compiled for, read from
    torch itself (no GPU needed)."""
    from importlib import metadata

    out = {}
    for name in ("transformers", "torch", "huggingface-hub", "tokenizers"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    try:
        import torch

        out["cuda"] = torch.version.cuda
        flags = getattr(getattr(torch, "_C", None), "_cuda_getArchFlags", None)
        out["cuda_arch"] = flags().split() if flags else None
        out["cuda_arch_list"] = torch.cuda.get_arch_list()
    except ImportError:
        out["cuda"], out["cuda_arch"], out["cuda_arch_list"] = None, None, None
    return out


def _gpu_name():
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        return None


def run_transcribe(job_input):
    started = time.monotonic()
    tmp = None
    try:
        audio_url, language = validate_input(job_input)

        tmp = tempfile.mkdtemp(prefix="transcribe-")
        audio_path = os.path.join(tmp, "audio")
        t0 = time.monotonic()
        size = _download(audio_url, audio_path)
        download_ms = int((time.monotonic() - t0) * 1000)

        audio = _load_audio(audio_path)
        duration = len(audio) / float(SAMPLE_RATE)
        if duration <= 0:
            raise TranscribeError("audio")

        text, chunks, truncated, settings, transcribe_ms, peak = transcribe(audio, language)
        word_count = len(text.split())
        exec_ms = int((time.monotonic() - started) * 1000)
        log.info(
            "transcribed language=%s chunks=%d truncated=%d words=%d audio_s=%.1f bytes=%d download_ms=%d "
            "weights_fetch_ms=%d transcribe_ms=%d exec_ms=%d peak_gpu_mb=%s",
            language, len(chunks), len(truncated), word_count, duration, size, download_ms,
            settings["weights_fetch_ms"], transcribe_ms, exec_ms, peak,
        )
        return {
            "transcribed": True,
            "reason": None,
            "engine": ENGINE,
            "engine_id": f"{ENGINE}@{IMAGE_TAG}",
            "image_tag": IMAGE_TAG,
            "language": language,
            "detected_language": None,
            "text": text,
            "chunks": chunks,
            "chunk_count": len(chunks),
            "truncated_chunks": truncated,
            "word_count": word_count,
            "audio_secs": round(duration, 3),
            "download_ms": download_ms,
            "transcribe_ms": transcribe_ms,
            "exec_ms": exec_ms,
            "peak_gpu_mb": peak,
            "gpu_name": _gpu_name(),
            "settings": settings,
            "versions": _versions(),
        }
    except TranscribeError as exc:
        log.info("not transcribed reason=%s", exc.reason)
        return _failure(exc.reason, started)
    except Exception as exc:  # never raise to RunPod
        log.warning("not transcribed reason=error type=%s", type(exc).__name__)
        return _failure("error", started)
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


def handler(job):
    return run_transcribe((job or {}).get("input"))


if __name__ == "__main__":
    import runpod

    runpod.serverless.start({"handler": handler})
