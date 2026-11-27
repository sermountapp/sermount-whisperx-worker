"""RunPod serverless handler for the NeMo trial image (Dockerfile.nemo). One mode only.

TRANSCRIBE ("mode": "transcribe"): speech to text with word timings through one of two
NVIDIA NeMo models, for the transcription bake-off. Same job contract as the whisperx
image's transcribe mode (handler.py v0.2.1), so the bake-off script needs no new client:

    {"mode": "transcribe", "audio_url": "https://...", "language": "en"|"es",
     "engine": "parakeet-tdt-0.6b-v3"|"canary-1b-v2", "options": {...}}   # bounded per engine

    parakeet-tdt-0.6b-v3 = FastConformer-TDT, 25 languages. Local attention by default
                           (full attention is bounded by audio length; sermons are long).
                           Word times from the TDT decoder itself.
    canary-1b-v2         = FastConformer encoder + Transformer decoder (AED). Transcribes
                           with source_lang == target_lang == the job language (never
                           translation). Word times come from the CTC timestamp model that
                           ships inside the same .nemo (NeMo forced-aligns the decoder's text
                           with it); long audio is cut into 30-40 s chunks, 1 s overlap.

This image never aligns: an input without "mode": "transcribe" is refused (reason "mode").

Output: the v0.2.1 transcribe keys plus "detected_language" (always null on NeMo 3.0.0:
neither model's output carries one; settings say "language_source": "job"). Words carry
"score": null (NeMo timestamps have no per-word probability).

Privacy: the audio lives in a temp dir deleted in a `finally`; nothing here logs words,
text or the URL. NeMo's and Lightning's loggers are pinned to WARNING after import (NeMo
resets its own to INFO when imported).
"""

import logging
import math
import os
import shutil
import subprocess
import tempfile
import time
import wave

import requests

IMAGE_TAG = "nemo-v0.1.0"  # bump with every change to this image; see README "NeMo trial image"

MODEL_DIR = os.environ.get("MODEL_DIR", "/models")

# One source of truth for the pins: download_models_nemo.py imports this table.
# Hub revision + sha256 of the .nemo, checked at build; the archive is unpacked at build
# into MODEL_DIR/<engine>/ so a cold start never re-extracts it (Canary is 6.4 GB).
MODELS = {
    "parakeet-tdt-0.6b-v3": {
        "repo": "nvidia/parakeet-tdt-0.6b-v3",
        "revision": "541d1f99c6b0c3cd0b11a95167540bb8edefd82b",  # pragma: allowlist secret (Hub commit id, public)
        "file": "parakeet-tdt-0.6b-v3.nemo",
        "sha256": "3cbdc85877e668ca7b82d0d56770eb1fac76691f55d6b97545e8d61ca588d10d",  # pragma: allowlist secret (public file hash)
        "size": 2509332480,
        "members": ("model_config.yaml", "model_weights.ckpt"),
    },
    "canary-1b-v2": {
        "repo": "nvidia/canary-1b-v2",
        "revision": "d455706339a6b32e1aa40f82c713a482a0c938e2",  # pragma: allowlist secret (Hub commit id, public)
        "file": "canary-1b-v2.nemo",
        "sha256": "ae5ef1bf06812a95a1594a8f5f0ee9c51f35418e5ba96939fa6b98ab00431094",  # pragma: allowlist secret (public file hash)
        "size": 6358958080,
        "members": ("model_config.yaml", "model_weights.ckpt",
                    "timestamps_asr_model_config.yaml", "timestamps_asr_model_weights.ckpt"),
    },
}
ENGINES = tuple(MODELS)
PARAKEET, CANARY = ENGINES
SUPPORTED_LANGUAGES = {"en", "es"}

# Parakeet: the card's long-audio recipe is local attention with a [n, n] context (the
# subsampling-conv chunking factor is already NeMo's default, 1 = auto). Full attention
# tops out around 24 min on an 80 GB A100, so `full` exists only to score a short file
# both ways.
PARAKEET_DEFAULTS = {"attention": "local", "att_context": 256}
PARAKEET_BOUNDS = {"attention": ("choice", ("local", "full")), "att_context": (int, 64, 1024)}
PARAKEET_FULL = ("rel_pos", [-1, -1])  # the model's own config (model_config.yaml encoder)
# Canary: beam_size is a decoding cost knob only; the model's config ships beam_size 1.
CANARY_DEFAULTS = {"beam_size": 1}
CANARY_BOUNDS = {"beam_size": (int, 1, 5)}
OPTION_SPECS = {PARAKEET: (PARAKEET_DEFAULTS, PARAKEET_BOUNDS), CANARY: (CANARY_DEFAULTS, CANARY_BOUNDS)}

SAMPLE_RATE = 16000
MAX_AUDIO_BYTES = 1024 * 1024 * 1024
DOWNLOAD_TIMEOUT = (10, 120)  # connect, read (seconds between bytes)
DOWNLOAD_CHUNK = 1024 * 1024
FFMPEG_TIMEOUT = 600

# urllib3 (under requests) logs full request paths at DEBUG, and a signed URL's path
# carries its token. Pinned at WARNING whatever the root level is.
logging.getLogger("urllib3").setLevel(logging.WARNING)
QUIET_LOGGERS = ("nemo_logger", "nemo", "lightning", "lightning.pytorch", "pytorch_lightning")

log = logging.getLogger("nemo-trial")
if not log.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s nemo-trial %(message)s"))
    log.addHandler(_h)
log.setLevel(logging.INFO)
log.propagate = False

_ENGINES = {}  # engine -> {"model": ..., "state": {...}}, loaded on first use per worker


class TranscribeError(Exception):
    """Expected failure; `reason` is the one-word code returned to the caller."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _transcribe_failure(reason, started, engine=None):
    return {
        "transcribed": False,
        "reason": reason,
        "engine": engine,
        "segments": [],
        "words": [],
        "model": engine,
        "image_tag": IMAGE_TAG,
        "exec_ms": int((time.monotonic() - started) * 1000),
    }


def _bounded(value, kind, lo, hi=None):
    """One option value checked against its kind and bounds, or TranscribeError."""
    if kind == "choice":
        if not isinstance(value, str) or value not in lo:
            raise TranscribeError("options")
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TranscribeError("options")
    if kind is int and value != int(value):
        raise TranscribeError("options")
    value = kind(value)
    if not math.isfinite(value) or not (lo <= value <= hi):
        raise TranscribeError("options")
    return value


def validate_transcribe_input(job_input):
    """Return (audio_url, language, engine, options) or raise TranscribeError.

    language is required and pinned, never detected (same rule as v0.2.x)."""
    if not isinstance(job_input, dict):
        raise TranscribeError("input")
    if job_input.get("mode") != "transcribe":
        raise TranscribeError("mode")
    audio_url = job_input.get("audio_url")
    if not isinstance(audio_url, str) or not audio_url.startswith(("https://", "http://")):
        raise TranscribeError("input")
    language = job_input.get("language")
    if not isinstance(language, str):
        raise TranscribeError("input")
    if language.lower() not in SUPPORTED_LANGUAGES:
        raise TranscribeError("language")
    engine = job_input.get("engine")
    if engine not in ENGINES:
        raise TranscribeError("engine")
    raw = job_input.get("options") or {}
    if not isinstance(raw, dict):
        raise TranscribeError("input")
    defaults, bounds = OPTION_SPECS[engine]
    options = dict(defaults)
    for key, value in raw.items():
        if key not in bounds:
            raise TranscribeError("options")
        options[key] = _bounded(value, *bounds[key])
    return audio_url, language.lower(), engine, options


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


def _decode(src, dest):
    """16 kHz mono 16-bit WAV via ffmpeg (from the base image); returns seconds.
    ffmpeg's stderr is discarded, never logged."""
    try:
        subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", src,
             "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", dest],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=FFMPEG_TIMEOUT,
        )
        with wave.open(dest, "rb") as wav:
            return wav.getnframes() / float(wav.getframerate())
    except (subprocess.SubprocessError, OSError, wave.Error, EOFError, ZeroDivisionError):
        raise TranscribeError("audio")


def _quiet_nemo():
    """NeMo sets its logger to INFO at import, so this runs after the import."""
    from nemo.utils import logging as nemo_logging

    nemo_logging.setLevel(logging.WARNING)
    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def _model_path(engine):
    return os.path.join(MODEL_DIR, engine)


def _get_engine(engine):
    """Restore one model from its build-time extracted directory, once per worker."""
    if engine not in _ENGINES:
        import torch
        from nemo.collections.asr.models import ASRModel
        from nemo.core.connectors.save_restore_connector import SaveRestoreConnector

        _quiet_nemo()
        path = _model_path(engine)
        connector = SaveRestoreConnector()
        connector.model_extracted_dir = path
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = ASRModel.restore_from(path, map_location=torch.device(device), save_restore_connector=connector)
        model.eval()
        _quiet_nemo()  # restore can re-create handlers; pin again
        state = {"device": device}
        if engine == CANARY:
            state["timestamp_model_present"] = getattr(model, "timestamps_asr_model", None) is not None
            state["beam_size"] = CANARY_DEFAULTS["beam_size"]
        else:
            state["attention"] = "full"  # the restored model's own config
            state["att_context"] = None
        _ENGINES[engine] = {"model": model, "state": state}
    return _ENGINES[engine]


def _apply_parakeet_options(entry, options):
    """Change the attention model only when the job asks for a different one, so a run of
    local-attention jobs applies it once per worker process."""
    model, state = entry["model"], entry["state"]
    want = (options["attention"], options["att_context"] if options["attention"] == "local" else None)
    if (state["attention"], state["att_context"]) == want:
        return False
    if want[0] == "local":
        model.change_attention_model("rel_pos_local_attn", [want[1], want[1]])
    else:
        model.change_attention_model(*PARAKEET_FULL)
    state["attention"], state["att_context"] = want
    _quiet_nemo()
    return True


def _apply_canary_options(entry, options):
    model, state = entry["model"], entry["state"]
    if state["beam_size"] == options["beam_size"]:
        return False
    from omegaconf import open_dict

    cfg = model.cfg.decoding
    with open_dict(cfg):
        cfg.beam.beam_size = options["beam_size"]
    model.change_decoding_strategy(cfg)
    state["beam_size"] = options["beam_size"]
    _quiet_nemo()
    return True


def _first_hypothesis(result):
    """transcribe() returns a list of Hypothesis; older RNNT paths returned (best, all)."""
    if isinstance(result, tuple):
        result = result[0]
    if not result:
        raise TranscribeError("timestamps")
    return result[0]


def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def hypothesis_output(hyp):
    """(segments, words) from one NeMo Hypothesis with timestamps.

    Word entries are {"word", "start", "end", "start_offset", "end_offset"} in seconds
    (read from NeMo 3.0.0 on samples/jfk.wav); punctuation stays attached ("so,").
    No word list -> TranscribeError("timestamps"): a result without timings is a failure,
    never an empty transcript marked transcribed."""
    ts = getattr(hyp, "timestamp", None)
    ts = ts if isinstance(ts, dict) else {}
    words = []
    for w in ts.get("word") or []:
        token = str(w.get("word") or "").strip()
        start, end = _num(w.get("start")), _num(w.get("end"))
        if not token or start is None or end is None:
            continue
        words.append({"w": token, "start": round(start, 3), "end": round(end, 3), "score": None})
    if not words:
        raise TranscribeError("timestamps")
    segments = []
    for s in ts.get("segment") or []:
        text = str(s.get("segment") or "").strip()
        start, end = _num(s.get("start")), _num(s.get("end"))
        if text and start is not None and end is not None:
            segments.append({"start": round(start, 3), "end": round(end, 3), "text": text})
    if not segments:
        raise TranscribeError("timestamps")
    return segments, words


def transcribe_parakeet(wav_path, language, options):
    entry = _get_engine(PARAKEET)
    changed = _apply_parakeet_options(entry, options)
    t0 = time.monotonic()
    hyp = _first_hypothesis(entry["model"].transcribe([wav_path], batch_size=1, timestamps=True, verbose=False))
    transcribe_ms = int((time.monotonic() - t0) * 1000)
    segments, words = hypothesis_output(hyp)
    local = options["attention"] == "local"
    settings = {
        **options, "att_context": options["att_context"] if local else None,
        "self_attention_model": "rel_pos_local_attn" if local else PARAKEET_FULL[0],
        "att_context_size": [options["att_context"]] * 2 if local else PARAKEET_FULL[1],
        "attention_changed_this_job": changed,
        "decoding": "TDT greedy (model config)", "timestamps": True, "batch_size": 1,
    }
    return segments, words, settings, transcribe_ms


def transcribe_canary(wav_path, language, options):
    entry = _get_engine(CANARY)
    _apply_canary_options(entry, options)
    present = entry["state"]["timestamp_model_present"]
    t0 = time.monotonic()
    hyp = _first_hypothesis(entry["model"].transcribe(
        [wav_path], batch_size=1, timestamps=True, verbose=False,
        source_lang=language, target_lang=language,
    ))
    transcribe_ms = int((time.monotonic() - t0) * 1000)
    segments, words = hypothesis_output(hyp)
    settings = {
        **options, "source_lang": language, "target_lang": language, "timestamps": True, "batch_size": 1,
        "timestamp_model_present": present,
        "word_timing": "CTC forced alignment (timestamps_asr_model in the .nemo)" if present
                       else "decoder timestamp tokens",
        # NeMo enables chunking for a single file only when the timestamp model is present.
        "long_form_chunking": present, "chunk_secs": "30-40, 1 s overlap" if present else None,
    }
    return segments, words, settings, transcribe_ms


TRANSCRIBERS = {PARAKEET: transcribe_parakeet, CANARY: transcribe_canary}


def _versions():
    from importlib import metadata

    out = {}
    for name in ("nemo-toolkit", "torch"):
        try:
            out[name.split("-")[0]] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name.split("-")[0]] = None
    try:
        import torch

        out["cuda"] = torch.version.cuda
    except ImportError:
        out["cuda"] = None
    return out


def _gpu_peak_reset():
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:  # noqa: BLE001 (telemetry only)
        pass


def _gpu_peak_mb():
    try:
        import torch

        if torch.cuda.is_available():
            return int(torch.cuda.max_memory_allocated() / (1024 * 1024))
    except Exception:  # noqa: BLE001 (telemetry only)
        pass
    return None


def run_transcribe(job_input):
    started = time.monotonic()
    tmp = None
    engine = job_input.get("engine") if isinstance(job_input, dict) else None
    engine = engine if engine in ENGINES else None
    try:
        audio_url, language, engine, options = validate_transcribe_input(job_input)

        tmp = tempfile.mkdtemp(prefix="transcribe-")
        src = os.path.join(tmp, "audio")
        wav_path = os.path.join(tmp, "audio16k.wav")
        t0 = time.monotonic()
        size = _download(audio_url, src)
        download_ms = int((time.monotonic() - t0) * 1000)

        duration = _decode(src, wav_path)
        if duration <= 0:
            raise TranscribeError("audio")

        _gpu_peak_reset()
        segments, words, settings, transcribe_ms = TRANSCRIBERS[engine](wav_path, language, options)
        entry = _ENGINES[engine]
        settings = {**settings, "language_source": "job", "device": entry["state"]["device"],
                    "restored_from": "build-time extracted .nemo directory",
                    "peak_gpu_mem_mb": _gpu_peak_mb()}

        exec_ms = int((time.monotonic() - started) * 1000)
        log.info(
            "transcribed engine=%s language=%s segments=%d words=%d audio_s=%.1f bytes=%d "
            "download_ms=%d transcribe_ms=%d exec_ms=%d peak_gpu_mb=%s",
            engine, language, len(segments), len(words), duration, size,
            download_ms, transcribe_ms, exec_ms, settings["peak_gpu_mem_mb"],
        )
        revision = MODELS[engine]["revision"]
        return {
            "transcribed": True,
            "reason": None,
            "engine": engine,
            "engine_id": f"{engine}@{revision[:10]}@{IMAGE_TAG}",
            "model": engine,
            "language": language,
            "detected_language": None,
            "segments": segments,
            "words": words,
            "settings": settings,
            "versions": _versions(),
            "image_tag": IMAGE_TAG,
            "exec_ms": exec_ms,
            "download_ms": download_ms,
            "segment_count": len(segments),
            "word_count": len(words),
            "scored_count": 0,
            "audio_secs": round(duration, 3),
            "words_synthesised": 0,
            "transcribe_ms": transcribe_ms,
            "align_ms": 0,
        }
    except TranscribeError as exc:
        log.info("not transcribed reason=%s", exc.reason)
        return _transcribe_failure(exc.reason, started, engine)
    except Exception as exc:  # never raise to RunPod
        log.warning("not transcribed reason=error type=%s", type(exc).__name__)
        return _transcribe_failure("error", started, engine)
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


def handler(job):
    return run_transcribe((job or {}).get("input"))


if __name__ == "__main__":
    import runpod

    runpod.serverless.start({"handler": handler})
