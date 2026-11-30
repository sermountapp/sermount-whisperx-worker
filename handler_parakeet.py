"""RunPod serverless handler for the TRIAL Parakeet holes image (branch trial/parakeet-holes, never merged;
sermount-web docs/parakeet-holes-gpu-trial-brief.md). It is the production handler (production/transcribe @
33861fc) plus ONE `options` object with five switches, to find what makes the GPU skip stretches of speech:

    cuda_graphs  true | false            default true  (NeMo greedy_batch TDT decoder's CUDA graphs)
    strategy     "greedy_batch" | "greedy"   default "greedy_batch" (the restored model's config)
    tf32         true | false            default: torch 2.12.1's own (matmul off, cuDNN on), untouched
    piece_secs   300 | 450 | 900         default 900
    slices       up to 40 [start, end] pairs in seconds: each slice transcribed ALONE, words on the audio clock

No `options` key = the production code path: nothing is changed on the model or on torch.backends. An empty
options object, a non-object, or any other key is refused (reason "options"); a bad value is refused by name
(reason "options.<key>"). The result adds one key, "trial": the settings IN EFFECT read back from the model
and torch.backends after the job, the GPU's name and the torch build. Everything below this paragraph is the
production docstring.

---

RunPod serverless handler for the PRODUCTION Parakeet image (Dockerfile.parakeet): pass one of
the two-pass transcription design (sermount-web docs/two-pass-transcription-brief.md, Part W).

One job shape, nothing tunable:

    {"mode": "transcribe", "audio_url": "https://...", "language": "en"|"es"}

`engine` may be sent and must then be "parakeet-tdt-0.6b-v3". Any `options` key at all is refused
(reason "options"), as is any other key (reason "input"). Every job runs the setting the bake-off
measured (the trial nemo-v0.1.2 row parakeet-local-chunk900): Parakeet-TDT-0.6B-v3, local
attention [256, 256], the audio cut into pieces of at most 900 s at the quietest 0.3 s inside the
last 20 s before each boundary (no overlap, no dropped samples), greedy TDT decoding, no phrase
boosting. One 77-minute piece ran out of memory on a 24 GB card; 900 s pieces peaked at 8.2 GB.

Output: the trial image's transcribe keys (v0.2.1 contract) plus "detected_language" (always
null: NeMo 3.0.0 returns none; settings say "language_source": "job"). Words carry
"score": null (TDT timestamps have no per-word probability). engine_id is
"<engine>/<model>@<image_tag>"; the app stores it as the transcript's provenance.

Known limit (two-pass brief): Parakeet can drop speech that follows a pause after preceding
speech in the same input (sermon 6 lost its last 12.6 s; the stretch transcribes on its own).
Pass two, the reference decoder, restores it. Not patched here.

GPU: torch 2.12.1+cu129, compiled for sm_75 to sm_120 (Turing to Blackwell, no V100);
`versions` reports the build and the arch list read from torch itself.

Privacy: the audio lives in a temp dir deleted in a `finally`; nothing here logs words, text or
the URL. NeMo's and Lightning's loggers are pinned to WARNING after import.
"""

import array
import copy
import logging
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import wave

import requests

IMAGE_TAG = "parakeet-holes-trial-v0.1.0"  # TRIAL image (production was parakeet-v1.0.0); bump with every change

MODEL_DIR = os.environ.get("MODEL_DIR", "/models")

ENGINE = "parakeet-tdt-0.6b-v3"
# One source of truth for the pin: download_models_parakeet.py imports it. Hub revision and
# sha256 of the .nemo are checked at build; the archive is unpacked at build into
# MODEL_DIR/<engine>/ so a cold start never re-extracts it.
MODEL = {
    "repo": "nvidia/parakeet-tdt-0.6b-v3",
    "revision": "541d1f99c6b0c3cd0b11a95167540bb8edefd82b",  # pragma: allowlist secret (Hub commit id, public)
    "file": "parakeet-tdt-0.6b-v3.nemo",
    "sha256": "3cbdc85877e668ca7b82d0d56770eb1fac76691f55d6b97545e8d61ca588d10d",  # pragma: allowlist secret (public file hash)
    "size": 2509332480,
    "members": ("model_config.yaml", "model_weights.ckpt"),
}
SUPPORTED_LANGUAGES = {"en", "es"}
ALLOWED_KEYS = {"mode", "audio_url", "language", "engine", "options"}
OPTION_KEYS = ("cuda_graphs", "strategy", "tf32", "piece_secs", "slices")
STRATEGIES = ("greedy_batch", "greedy")
PIECE_SECS = (300, 450, 900)
MAX_SLICES = 40

# The fixed setting (two-pass brief, decisions; trial row parakeet-local-chunk900).
ATT_CONTEXT = 256
CHUNK_SECS = 900
QUIET_SEARCH_SECS = 20.0  # look this far back from each CHUNK_SECS boundary for a pause
QUIET_SPAN_SECS = 0.3     # the stretch whose energy is compared; the cut is its middle
QUIET_HOP_SECS = 0.01     # energy is summed per 10 ms hop, then over the span's hops

SAMPLE_RATE = 16000
MAX_AUDIO_BYTES = 1024 * 1024 * 1024
DOWNLOAD_TIMEOUT = (10, 120)  # connect, read (seconds between bytes)
DOWNLOAD_CHUNK = 1024 * 1024
FFMPEG_TIMEOUT = 600

# urllib3 (under requests) logs full request paths at DEBUG, and a signed URL's path
# carries its token. Pinned at WARNING whatever the root level is.
logging.getLogger("urllib3").setLevel(logging.WARNING)
QUIET_LOGGERS = ("nemo_logger", "nemo", "lightning", "lightning.pytorch", "pytorch_lightning")

log = logging.getLogger("parakeet")
if not log.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s parakeet %(message)s"))
    log.addHandler(_h)
log.setLevel(logging.INFO)
log.propagate = False

_LOADED = {}  # "model" and "device", restored on the first job per worker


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
        "model": ENGINE,
        "image_tag": IMAGE_TAG,
        "exec_ms": int((time.monotonic() - started) * 1000),
    }


def validate_options(opts):
    """The trial switches, each checked; returns a clean dict. Not a dict, empty, or any key outside
    OPTION_KEYS -> "options"; a bad value -> "options.<key>"."""
    if not isinstance(opts, dict) or not opts or set(opts) - set(OPTION_KEYS):
        raise TranscribeError("options")
    out = {}
    for key in ("cuda_graphs", "tf32"):
        if key in opts:
            if not isinstance(opts[key], bool):
                raise TranscribeError(f"options.{key}")
            out[key] = opts[key]
    if "strategy" in opts:
        if opts["strategy"] not in STRATEGIES:
            raise TranscribeError("options.strategy")
        out["strategy"] = opts["strategy"]
    if "piece_secs" in opts:
        v = opts["piece_secs"]
        if isinstance(v, bool) or v not in PIECE_SECS:
            raise TranscribeError("options.piece_secs")
        out["piece_secs"] = int(v)
    if "slices" in opts:
        sl = opts["slices"]
        if not isinstance(sl, list) or not 1 <= len(sl) <= MAX_SLICES:
            raise TranscribeError("options.slices")
        clean = []
        for pair in sl:
            if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                    or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in pair)
                    or not 0 <= pair[0] < pair[1]):
                raise TranscribeError("options.slices")
            clean.append([float(pair[0]), float(pair[1])])
        out["slices"] = clean
    return out


def validate_input(job_input):
    """Return (audio_url, language, options or None) or raise TranscribeError. The production contract
    plus one `options` object (validate_options); any other key is refused."""
    if not isinstance(job_input, dict):
        raise TranscribeError("input")
    if job_input.get("mode") != "transcribe":
        raise TranscribeError("mode")
    opts = validate_options(job_input["options"]) if "options" in job_input else None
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
    return audio_url, language.lower(), opts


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


def _model_path():
    return os.path.join(MODEL_DIR, ENGINE)


def _get_model():
    """Restore Parakeet from its build-time extracted directory once per worker, and set local
    attention [256, 256] once (the restored checkpoint is full attention)."""
    if "model" not in _LOADED:
        import torch
        from nemo.collections.asr.models import ASRModel
        from nemo.core.connectors.save_restore_connector import SaveRestoreConnector

        _quiet_nemo()
        connector = SaveRestoreConnector()
        connector.model_extracted_dir = _model_path()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = ASRModel.restore_from(_model_path(), map_location=torch.device(device),
                                      save_restore_connector=connector)
        model.eval()
        model.change_attention_model("rel_pos_local_attn", [ATT_CONTEXT, ATT_CONTEXT])
        _quiet_nemo()  # restore and the attention change can re-create handlers; pin again
        _LOADED.update(model=model, device=device, decoding_cfg=copy.deepcopy(model.cfg.decoding))
    return _LOADED["model"]


def _decoder_settings(model):
    """What the decoder actually is: strategy as configured, and whether the TDT label-looping
    computer is in use."""
    cfg = model.cfg.decoding
    inner = getattr(getattr(model, "decoding", None), "decoding", None)
    return {"decoding_strategy": cfg.strategy,
            "loop_labels": getattr(inner, "decoding_computer", None) is not None}


DEFAULT_DECODING = ("greedy_batch", True)  # (strategy, CUDA graphs allowed): the restored model's own state
_TORCH_DEFAULTS = {}  # torch.backends TF32 flags as torch set them, read once before any job touches them


def _torch_defaults():
    import torch

    if not _TORCH_DEFAULTS:
        _TORCH_DEFAULTS.update(matmul=torch.backends.cuda.matmul.allow_tf32, cudnn=torch.backends.cudnn.allow_tf32)
    return _TORCH_DEFAULTS


def apply_options(model, opts):
    """Put the model and torch.backends in the state this job asks for. No options: only a model a
    previous job changed is put back (the decoder rebuilt from the config snapshot taken at restore) and
    torch's TF32 flags are reset to torch's own; a fresh worker is not touched at all, so the first job
    with no options is exactly the production path. NeMo: change_decoding_strategy() rebuilds the
    decoder and writes cfg.decoding (rnnt_bpe_models.py:387-436); transcribe(timestamps=True) only
    rebuilds from that same cfg (rnnt_models.py:292-315); the encoder's local attention is untouched
    (mixins.py:523-566 changes the encoder only)."""
    import torch

    opts = opts or {}
    want = (opts.get("strategy", DEFAULT_DECODING[0]), opts.get("cuda_graphs", DEFAULT_DECODING[1]))
    _LOADED["touched"] = True
    if want != _LOADED.get("decoding_state", DEFAULT_DECODING):
        cfg = copy.deepcopy(_LOADED["decoding_cfg"])
        try:
            from omegaconf import DictConfig, open_dict
        except ImportError:  # the shape tests run without omegaconf
            DictConfig, open_dict = (), None
        ctx = open_dict(cfg) if isinstance(cfg, DictConfig) else _nullctx()
        with ctx:
            cfg.strategy = want[0]
            cfg.greedy.use_cuda_graph_decoder = want[1]
        model.change_decoding_strategy(cfg, verbose=False)
        _LOADED["decoding_state"] = want
    d = _torch_defaults()
    tf32 = opts.get("tf32")
    matmul, cudnn = (tf32, tf32) if tf32 is not None else (d["matmul"], d["cudnn"])
    if (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32) != (matmul, cudnn):
        torch.backends.cuda.matmul.allow_tf32 = matmul
        torch.backends.cudnn.allow_tf32 = cudnn


class _nullctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _flag(obj, *path):
    for name in path:
        obj = getattr(obj, name, None)
    return None if obj is None else bool(obj)


def trial_readback(model, opts, piece_secs):
    """The settings IN EFFECT, read from the model and torch after the job, never echoed from the input."""
    import torch

    inner = getattr(getattr(model, "decoding", None), "decoding", None)
    computer = getattr(inner, "decoding_computer", None)
    mode = getattr(computer, "cuda_graphs_mode", None)
    gpu = None
    try:
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001 (telemetry only)
        pass
    return {
        "options": opts or {},
        "decoding_strategy": str(model.cfg.decoding.strategy),
        "decoder_class": type(inner).__name__ if inner is not None else None,
        "cuda_graphs_allowed": bool(getattr(computer, "allow_cuda_graphs", False)) if computer is not None else None,
        "cuda_graphs_mode": (getattr(mode, "value", None) or str(mode)) if mode is not None else None,
        "tf32_matmul": _flag(torch, "backends", "cuda", "matmul", "allow_tf32"),
        "tf32_cudnn": _flag(torch, "backends", "cudnn", "allow_tf32"),
        "cudnn_benchmark": _flag(torch, "backends", "cudnn", "benchmark"),
        "float32_matmul_precision": getattr(torch, "get_float32_matmul_precision", lambda: None)(),
        "piece_secs": piece_secs,
        "gpu_name": gpu,
        "torch": getattr(torch, "__version__", None),
    }


def _hop_energies(src, first, count, hop):
    """Sum of squared 16-bit samples per hop over [first, first + count) frames of an open mono WAV."""
    src.setpos(first)
    samples = array.array("h")
    samples.frombytes(src.readframes(count))
    if sys.byteorder != "little":
        samples.byteswap()
    return [sum(x * x for x in samples[i:i + hop]) for i in range(0, len(samples) - hop + 1, hop)]


def _quiet_cut(src, lo, hi, rate):
    """The frame to cut at between frames lo and hi: the middle of the lowest-energy
    QUIET_SPAN_SECS stretch starting inside [max(lo, hi - QUIET_SEARCH_SECS), hi).
    Ties go to the latest stretch (the longest piece). hi itself when the window is too short."""
    hop = max(1, int(QUIET_HOP_SECS * rate))
    span = max(1, int(round(QUIET_SPAN_SECS / QUIET_HOP_SECS)))
    first = max(lo, hi - int(QUIET_SEARCH_SECS * rate))
    energies = _hop_energies(src, first, hi - first, hop)
    if len(energies) < span:
        return hi
    window = sum(energies[:span])
    best, best_at = window, 0
    for i in range(1, len(energies) - span + 1):
        window += energies[i + span - 1] - energies[i - 1]
        if window <= best:
            best, best_at = window, i
    return first + best_at * hop + (span * hop) // 2


def _cut_wav(wav_path, chunk_secs, out_dir):
    """[(path, start_secs)] for consecutive pieces of a 16-bit mono WAV, each at most chunk_secs
    long, cut at a quiet point before each chunk_secs boundary. No overlap and no dropped frames:
    the pieces joined in order are the input. One piece when the audio is not longer."""
    with wave.open(wav_path, "rb") as src:
        params, rate, total = src.getparams(), src.getframerate(), src.getnframes()
        if src.getsampwidth() != 2 or src.getnchannels() != 1:
            raise TranscribeError("audio")
        step = int(chunk_secs * rate)
        starts = [0]
        while total - starts[-1] > step:
            starts.append(_quiet_cut(src, starts[-1] + 1, starts[-1] + step, rate))
        pieces = []
        for i, first in enumerate(starts):
            end = starts[i + 1] if i + 1 < len(starts) else total
            path = os.path.join(out_dir, f"chunk{i:03d}.wav")
            src.setpos(first)
            with wave.open(path, "wb") as dst:
                dst.setparams(params)
                dst.writeframes(src.readframes(end - first))
            pieces.append((path, first / float(rate)))
    return pieces


def _shift(segments, words, offset):
    return ([{**s, "start": round(s["start"] + offset, 3), "end": round(s["end"] + offset, 3)} for s in segments],
            [{**w, "start": round(w["start"] + offset, 3), "end": round(w["end"] + offset, 3)} for w in words])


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
    """(segments, words) from one NeMo Hypothesis with timestamps. Word entries are
    {"word", "start", "end", ...} in seconds (NeMo 3.0.0 on samples/jfk.wav); punctuation stays
    attached ("so,"). No word or segment list -> TranscribeError("timestamps"): a result without
    timings is a failure, never an empty transcript marked transcribed."""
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


def _gpu_allocated_mb():
    try:
        import torch

        if torch.cuda.is_available():
            return int(torch.cuda.memory_allocated() / (1024 * 1024))
    except Exception:  # noqa: BLE001 (telemetry only)
        pass
    return None


def transcribe(wav_path, piece_secs=None):
    """Parakeet on the fixed setting: pieces of at most CHUNK_SECS cut in pauses, each
    transcribed at local attention [256, 256], words and segments shifted by the piece's start.
    Trial: piece_secs replaces CHUNK_SECS for this job only."""
    model = _get_model()
    pieces = _cut_wav(wav_path, piece_secs or CHUNK_SECS, os.path.dirname(wav_path))
    segments, words, empty, piece_peaks, piece_allocated = [], [], 0, [], []
    t0 = time.monotonic()
    for path, offset in pieces:
        hyp = _first_hypothesis(model.transcribe([path], batch_size=1, timestamps=True, verbose=False))
        piece_peaks.append(_gpu_peak_mb())
        piece_allocated.append(_gpu_allocated_mb())
        try:
            segs, wds = hypothesis_output(hyp)
        except TranscribeError:
            empty += 1  # a silent piece; the job fails below only if no piece has words
            continue
        segs, wds = _shift(segs, wds, offset)
        segments += segs
        words += wds
    transcribe_ms = int((time.monotonic() - t0) * 1000)
    if not words:
        raise TranscribeError("timestamps")
    settings = {
        "attention": "local", "att_context": ATT_CONTEXT,
        "self_attention_model": "rel_pos_local_attn", "att_context_size": [ATT_CONTEXT, ATT_CONTEXT],
        "chunk_secs": piece_secs or CHUNK_SECS, "chunk_cut_mode": "quiet",
        "chunks": len(pieces), "chunk_cuts": [round(o, 3) for _, o in pieces[1:]], "empty_chunks": empty,
        "piece_peak_gpu_mb": piece_peaks, "piece_allocated_gpu_mb": piece_allocated,
        "boost": "off",
        **_decoder_settings(model),
        "decoding": "TDT greedy (model config)", "timestamps": True, "batch_size": 1,
    }
    return segments, words, settings, transcribe_ms


def transcribe_slices(wav_path, slices, duration):
    """Each [start, end] cut from the decoded 16 kHz mono WAV (frame-exact, the same file ffmpeg decoded
    for the whole-sermon path) and transcribed ALONE as its own input; words and segments moved onto
    the audio clock. A slice with no words gives empty lists, not a failed job."""
    model = _get_model()
    out = []
    with wave.open(wav_path, "rb") as src:
        params, rate, total = src.getparams(), src.getframerate(), src.getnframes()
        for i, (start, end) in enumerate(slices):
            stop = max(start, min(end, duration))  # a slice past the end of the audio is empty, never end < start
            first, last = min(total, int(round(start * rate))), min(total, int(round(stop * rate)))
            row = {"start": round(start, 3), "end": round(stop, 3), "segments": [], "words": []}
            if last > first:
                path = os.path.join(os.path.dirname(wav_path), f"slice{i:03d}.wav")
                src.setpos(first)
                with wave.open(path, "wb") as dst:
                    dst.setparams(params)
                    dst.writeframes(src.readframes(last - first))
                try:
                    hyp = _first_hypothesis(model.transcribe([path], batch_size=1, timestamps=True, verbose=False))
                    segs, wds = hypothesis_output(hyp)
                    row["segments"], row["words"] = _shift(segs, wds, first / float(rate))
                except TranscribeError:
                    pass
            out.append(row)
    return out


def _versions():
    """Package versions plus the CUDA build and the GPU architectures torch was compiled for,
    read from torch itself (no GPU needed), so a worker states which cards it can run on."""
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
        flags = getattr(getattr(torch, "_C", None), "_cuda_getArchFlags", None)
        out["cuda_arch"] = flags().split() if flags else None
    except ImportError:
        out["cuda"], out["cuda_arch"] = None, None
    out["gpu_support"] = "sm_75 to sm_120 (Turing to Blackwell); no V100 or older"
    return out


def run_transcribe(job_input):
    started = time.monotonic()
    tmp = None
    try:
        audio_url, language, opts = validate_input(job_input)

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
        model = _get_model()
        if opts is not None or _LOADED.get("touched"):
            apply_options(model, opts)
        piece_secs = (opts or {}).get("piece_secs")
        if opts and "slices" in opts:
            t1 = time.monotonic()
            sliced = transcribe_slices(wav_path, opts["slices"], duration)
            exec_ms = int((time.monotonic() - started) * 1000)
            n_words = sum(len(r["words"]) for r in sliced)
            log.info("slices=%d words=%d audio_s=%.1f exec_ms=%d", len(sliced), n_words, duration, exec_ms)
            return {"transcribed": True, "reason": None, "engine": ENGINE, "engine_id": f"nemo/{ENGINE}@{IMAGE_TAG}",
                    "model": ENGINE, "language": language, "detected_language": None, "segments": [], "words": [],
                    "slices": sliced, "settings": {"language_source": "job", "device": _LOADED["device"],
                                                   "model_revision": MODEL["revision"],
                                                   "peak_gpu_mem_mb": _gpu_peak_mb()},
                    "versions": _versions(), "image_tag": IMAGE_TAG, "exec_ms": exec_ms, "download_ms": download_ms,
                    "segment_count": 0, "word_count": n_words, "scored_count": 0, "audio_secs": round(duration, 3),
                    "words_synthesised": 0, "transcribe_ms": int((time.monotonic() - t1) * 1000), "align_ms": 0,
                    "trial": trial_readback(model, opts, None)}
        segments, words, settings, transcribe_ms = transcribe(wav_path, piece_secs)
        settings = {**settings, "language_source": "job", "device": _LOADED["device"],
                    "restored_from": "build-time extracted .nemo directory",
                    "model_revision": MODEL["revision"],
                    "peak_gpu_mem_mb": _gpu_peak_mb()}

        exec_ms = int((time.monotonic() - started) * 1000)
        log.info(
            "transcribed language=%s segments=%d words=%d pieces=%d audio_s=%.1f bytes=%d "
            "download_ms=%d transcribe_ms=%d exec_ms=%d peak_gpu_mb=%s",
            language, len(segments), len(words), settings["chunks"], duration, size,
            download_ms, transcribe_ms, exec_ms, settings["peak_gpu_mem_mb"],
        )
        return {
            "transcribed": True,
            "reason": None,
            "engine": ENGINE,
            "engine_id": f"nemo/{ENGINE}@{IMAGE_TAG}",
            "model": ENGINE,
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
            "trial": trial_readback(_LOADED["model"], opts, piece_secs or CHUNK_SECS),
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
