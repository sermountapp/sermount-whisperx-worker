"""RunPod serverless handler for the PRODUCTION reference-decoder image (Dockerfile.decoder): pass
two of the two-pass transcription design (sermount-web docs/two-pass-transcription-brief.md, Part W).

One job shape, nothing tunable:

    {"mode": "transcribe", "audio_url": "https://...", "language": "en"|"es"}

`engine` may be sent and must then be "openai-whisper". Any `options` key at all is refused
(reason "options"), as is any other key (reason "input"). Every job runs the setting the bake-off
measured (the trial v0.2.3 row openai-whisper-v2): OpenAI's own decoder (openai-whisper 20250625)
on the original large-v2.pt, the package's Python API defaults: greedy at temperature 0 with the
0.2-step temperature fallback, condition_on_previous_text true, no VAD, word timestamps on.

Output: the trial image's transcribe keys plus "detected_language" (always null: the language is
pinned, never detected) and two lists the app would otherwise re-derive:
  stacked            [{start, words, min_score}]: a run of 2+ consecutive words sharing one start
                     time that holds 2+ consecutive words scored under 0.4 (the decoder inventing a
                     phrase; sermon 44 has exactly two, at 5:59.76 and 9:42.64).
  wordless_segments  [{start, end}]: segments whose text has no letter or digit (the decoder
                     writing "..." over a passage it dropped; sermon 38 has 20).
engine_id is "openai-whisper/large-v2@<image_tag>"; the app stores it as provenance.

GPU: torch 2.8.0 from PyPI is the CUDA 12.8 build, compiled for sm_70 to sm_120 (Volta to
Blackwell); `versions` reports the build and the arch list read from torch itself.

Privacy: the audio lives in a temp dir deleted in a `finally`; nothing here logs words, text or
the URL.
"""

import logging
import math
import os
import re
import shutil
import tempfile
import time

import requests

IMAGE_TAG = "decoder-v1.0.0"  # bump with every change to this image; see README "Production decoder image"

ENGINE = "openai-whisper"
MODEL_NAME = "large-v2"
MODEL_DIR = os.environ.get("MODEL_DIR", "/models")
# One source of truth for the pin: download_models_decoder.py imports it. OpenAI's CDN path
# segment IS the sha256 (openai-whisper 20250625's _MODELS table).
MODEL = {
    "url": ("https://openaipublic.azureedge.net/main/whisper/models/"
            "81f7c96c852ee8fc832187b0132e569d6c3065a3252ed18e56effd0b6a73e524/large-v2.pt"),  # pragma: allowlist secret (public file hash)
    "sha256": "81f7c96c852ee8fc832187b0132e569d6c3065a3252ed18e56effd0b6a73e524",  # pragma: allowlist secret (public file hash)
    "size": 3086999982,
}
MODEL_PATH = os.environ.get("OPENAI_WHISPER_PATH", os.path.join(MODEL_DIR, "openai-whisper", "large-v2.pt"))
SUPPORTED_LANGUAGES = {"en", "es"}
ALLOWED_KEYS = {"mode", "audio_url", "language", "engine"}

# The fixed setting (two-pass brief, decisions: pass two = greedy, API defaults).
CONDITION_ON_PREVIOUS_TEXT = True
STACKED_SCORE = 0.4   # a word scored under this counts toward a stacked phrase
STACKED_RUN = 2       # consecutive low words needed inside one same-start group

SAMPLE_RATE = 16000
MAX_AUDIO_BYTES = 1024 * 1024 * 1024
DOWNLOAD_TIMEOUT = (10, 120)  # connect, read (seconds between bytes)
DOWNLOAD_CHUNK = 1024 * 1024

# urllib3 (under requests) logs full request paths at DEBUG, and a signed URL's path
# carries its token. Pinned at WARNING whatever the root level is.
logging.getLogger("urllib3").setLevel(logging.WARNING)

log = logging.getLogger("decoder")
if not log.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s decoder %(message)s"))
    log.addHandler(_h)
log.setLevel(logging.INFO)
log.propagate = False

_LOADED = {}  # "model" and "device", loaded on the first job per worker


class TranscribeError(Exception):
    """Expected failure; `reason` is the one-word code returned to the caller."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _transcribe_failure(reason, started):
    return {
        "transcribed": False,
        "reason": reason,
        "engine": ENGINE,
        "segments": [],
        "words": [],
        "model": MODEL_NAME,
        "image_tag": IMAGE_TAG,
        "exec_ms": int((time.monotonic() - started) * 1000),
    }


def validate_input(job_input):
    """Return (audio_url, language) or raise TranscribeError. Nothing is tunable: an `options`
    key, whatever it holds, is refused; so is any key the contract does not name."""
    if not isinstance(job_input, dict):
        raise TranscribeError("input")
    if job_input.get("mode") != "transcribe":
        raise TranscribeError("mode")
    if "options" in job_input:
        raise TranscribeError("options")
    if set(job_input) - ALLOWED_KEYS:
        raise TranscribeError("input")
    if "engine" in job_input and job_input["engine"] != ENGINE:
        raise TranscribeError("engine")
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
    """16 kHz mono float32 via whisper.audio.load_audio (the package's own ffmpeg command, the
    same bytes the trial got from whisperx.load_audio). Any failure is reason "audio"."""
    import whisper

    try:
        return whisper.audio.load_audio(path)
    except Exception:
        raise TranscribeError("audio")


def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _get_model():
    """OpenAI's reference Whisper on the baked large-v2.pt, loaded once per worker. Loading by
    PATH leaves the model without its alignment heads (openai-whisper 20250625 __init__.py:141;
    only a load by name sets them), and those heads drive word_timestamps' DTW, so they are set
    explicitly from the package's own table."""
    if "model" not in _LOADED:
        import torch
        import whisper

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = whisper.load_model(MODEL_PATH, device=device)
        model.set_alignment_heads(whisper._ALIGNMENT_HEADS[MODEL_NAME])
        _LOADED.update(model=model, device=device)
    return _LOADED["model"]


def _package_defaults(fn, names):
    """The installed package's own defaults, read from its signature so `settings` reports what
    actually ran, not what this file believes."""
    import inspect

    params = inspect.signature(fn).parameters
    out = {}
    for n in names:
        value = params[n].default
        out[n] = list(value) if isinstance(value, tuple) else value
    return out


_HAS_LETTER_OR_DIGIT = re.compile(r"[^\W_]")


def wordless_segments(segments):
    """[{start, end}] for each segment whose text has no letter or digit in any script."""
    return [{"start": s["start"], "end": s["end"]} for s in segments
            if not _HAS_LETTER_OR_DIGIT.search(s.get("text") or "")]


def stacked_events(words):
    """[{start, words, min_score}] for each run of 2+ consecutive words sharing one start time
    that holds STACKED_RUN or more consecutive words scored under STACKED_SCORE. `words` is the
    group's size; `min_score` its lowest score."""
    out, i = [], 0
    while i < len(words):
        j = i
        while j + 1 < len(words) and words[j + 1]["start"] == words[i]["start"]:
            j += 1
        group = words[i:j + 1]
        if len(group) >= 2:
            run = longest = 0
            for w in group:
                low = w.get("score") is not None and w["score"] < STACKED_SCORE
                run = run + 1 if low else 0
                longest = max(longest, run)
            if longest >= STACKED_RUN:
                scores = [w["score"] for w in group if w.get("score") is not None]
                out.append({"start": group[0]["start"], "words": len(group), "min_score": min(scores)})
        i = j + 1
    return out


def transcribe(audio, language):
    """whisper.transcribe with the package defaults, the fixed setting above."""
    import whisper

    model = _get_model()
    t0 = time.monotonic()
    result = model.transcribe(
        audio, language=language, task="transcribe", word_timestamps=True,
        condition_on_previous_text=CONDITION_ON_PREVIOUS_TEXT, verbose=None,
    )
    transcribe_ms = int((time.monotonic() - t0) * 1000)

    segments, words = [], []
    temps, ratios, logprobs = [], [], []
    for seg in result.get("segments") or []:
        temps.append(_num(seg.get("temperature")) or 0.0)
        if _num(seg.get("compression_ratio")) is not None:
            ratios.append(_num(seg.get("compression_ratio")))
        if _num(seg.get("avg_logprob")) is not None:
            logprobs.append(_num(seg.get("avg_logprob")))
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        segments.append({"start": round(float(seg["start"]), 3), "end": round(float(seg["end"]), 3), "text": text})
        for w in seg.get("words") or []:
            token = (w.get("word") or "").strip()
            start, end = _num(w.get("start")), _num(w.get("end"))
            if not token or start is None or end is None:
                continue
            prob = _num(w.get("probability"))
            words.append({"w": token, "start": round(start, 3), "end": round(end, 3),
                          "score": None if prob is None else round(prob, 3)})
    defaults = _package_defaults(whisper.transcribe, (
        "temperature", "compression_ratio_threshold", "logprob_threshold", "no_speech_threshold",
        "hallucination_silence_threshold", "carry_initial_prompt", "initial_prompt", "clip_timestamps"))
    decode_defaults = _package_defaults(whisper.DecodingOptions, ("beam_size", "best_of"))
    settings = {"path": "reference", "model": MODEL_NAME, "vad": "none", **decode_defaults,
                "condition_on_previous_text": CONDITION_ON_PREVIOUS_TEXT, **defaults,
                "fp16": _LOADED["device"] == "cuda", "word_timestamps": True, "task": "transcribe",
                "alignment_heads": "large-v2 (set explicitly)", "device": _LOADED["device"],
                "fallback_segments": sum(1 for t in temps if t > 0),
                "compression_ratio_max": round(max(ratios), 3) if ratios else None,
                "avg_logprob_min": round(min(logprobs), 3) if logprobs else None,
                "stacked_rule": f"same-start group with {STACKED_RUN}+ consecutive words scored < {STACKED_SCORE}"}
    return segments, words, settings, transcribe_ms


def _versions():
    """Package versions plus the CUDA build and the GPU architectures torch was compiled for,
    read from torch itself (no GPU needed), so a worker states which cards it can run on."""
    from importlib import metadata

    out = {}
    for name in ("openai-whisper", "torch", "numba"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    try:
        import torch

        out["cuda"] = torch.version.cuda
        flags = getattr(getattr(torch, "_C", None), "_cuda_getArchFlags", None)
        out["cuda_arch"] = flags().split() if flags else None
    except ImportError:
        out["cuda"], out["cuda_arch"] = None, None
    out["gpu_support"] = "sm_70 to sm_120 (Volta to Blackwell)"
    return out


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

        segments, words, settings, transcribe_ms = transcribe(audio, language)
        if not words:
            raise TranscribeError("timestamps")
        stacked, wordless = stacked_events(words), wordless_segments(segments)
        scored = sum(1 for w in words if w["score"] is not None)
        exec_ms = int((time.monotonic() - started) * 1000)
        log.info(
            "transcribed language=%s segments=%d words=%d scored=%d stacked=%d wordless_segments=%d "
            "fallback_segments=%d audio_s=%.1f bytes=%d download_ms=%d transcribe_ms=%d exec_ms=%d",
            language, len(segments), len(words), scored, len(stacked), len(wordless),
            settings["fallback_segments"], duration, size, download_ms, transcribe_ms, exec_ms,
        )
        return {
            "transcribed": True,
            "reason": None,
            "engine": ENGINE,
            "engine_id": f"{ENGINE}/{MODEL_NAME}@{IMAGE_TAG}",
            "model": MODEL_NAME,
            "language": language,
            "detected_language": None,
            "segments": segments,
            "words": words,
            "stacked": stacked,
            "wordless_segments": wordless,
            "settings": settings,
            "versions": _versions(),
            "image_tag": IMAGE_TAG,
            "exec_ms": exec_ms,
            "download_ms": download_ms,
            "segment_count": len(segments),
            "word_count": len(words),
            "scored_count": scored,
            "audio_secs": round(duration, 3),
            "words_synthesised": 0,
            "transcribe_ms": transcribe_ms,
            "align_ms": 0,
        }
    except TranscribeError as exc:
        log.info("not transcribed reason=%s", exc.reason)
        return _transcribe_failure(exc.reason, started)
    except Exception as exc:  # never raise to RunPod
        log.warning("not transcribed reason=error type=%s", type(exc).__name__)
        return _transcribe_failure("error", started)
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


def handler(job):
    return run_transcribe((job or {}).get("input"))


if __name__ == "__main__":
    import runpod

    runpod.serverless.start({"handler": handler})
