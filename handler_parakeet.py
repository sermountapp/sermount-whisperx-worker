"""RunPod serverless handler for the PRODUCTION Parakeet image (Dockerfile.parakeet): pass one of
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

Second listen (v1.1.0; sermount-web docs/parakeet-second-listen-worker-brief.md): Parakeet can skip a
whole stretch of plain speech in context (sermon 14: four stretches, the same on every GPU run; sermon 6:
its last 12.6 s) and writes it in full when it hears the stretch alone. So every gap of 3 s or more in
the whole run's words, head and tail included, is heard again twice (padded 2 s and 5 s, each slice
alone), and rule D (keep_rule_d) decides what is kept. Always on; no option. A "second_listen" block
reports counts only, never text. It can never fail the job: on any error the whole run's result is
returned unchanged with second_listen.error set.

GPU: torch 2.12.1+cu129, compiled for sm_75 to sm_120 (Turing to Blackwell, no V100);
`versions` reports the build and the arch list read from torch itself.

Privacy: the audio lives in a temp dir deleted in a `finally`; nothing here logs words, text or
the URL. NeMo's and Lightning's loggers are pinned to WARNING after import.
"""

import array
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

IMAGE_TAG = "parakeet-v1.1.0"  # bump with every change to this image; see README "Production Parakeet image"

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
ALLOWED_KEYS = {"mode", "audio_url", "language", "engine"}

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
        _LOADED.update(model=model, device=device)
    return _LOADED["model"]


def _decoder_settings(model):
    """What the decoder actually is: strategy as configured, and whether the TDT label-looping
    computer is in use."""
    cfg = model.cfg.decoding
    inner = getattr(getattr(model, "decoding", None), "decoding", None)
    return {"decoding_strategy": cfg.strategy,
            "loop_labels": getattr(inner, "decoding_computer", None) is not None}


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


def transcribe(wav_path):
    """Parakeet on the fixed setting: pieces of at most CHUNK_SECS cut in pauses, each
    transcribed at local attention [256, 256], words and segments shifted by the piece's start."""
    model = _get_model()
    pieces = _cut_wav(wav_path, CHUNK_SECS, os.path.dirname(wav_path))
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
        "chunk_secs": CHUNK_SECS, "chunk_cut_mode": "quiet",
        "chunks": len(pieces), "chunk_cuts": [round(o, 3) for _, o in pieces[1:]], "empty_chunks": empty,
        "piece_peak_gpu_mb": piece_peaks, "piece_allocated_gpu_mb": piece_allocated,
        "boost": "off",
        **_decoder_settings(model),
        "decoding": "TDT greedy (model config)", "timestamps": True, "batch_size": 1,
    }
    return segments, words, settings, transcribe_ms


# ── the second listen (sermount-web docs/parakeet-second-listen-worker-brief.md, rule D) ──────────
# Parakeet can skip a whole stretch of plain speech in context and write it in full when it hears the
# stretch alone. Every gap of SL_GAP_MIN s or more (head and tail included) is cut from the decoded WAV
# twice, padded 2 s and 5 s, each slice transcribed alone; rule D decides what is kept. Always on.
# Everything from find_gaps to merge_second_listen is pure: no torch, no NeMo, no I/O.

SL_GAP_MIN = 3.0
SL_PADS = (2.0, 5.0)         # the listen whose words are kept, and the one that confirms it
SL_STACK = 3                 # a run of this many candidates on one start time is dropped
SL_ECHO_SECS = 0.3           # a candidate this close to the run's same neighbour word is an echo
SL_SHARE = 0.5               # confirmed share at or above which a gap's candidates are kept
SL_MAX_GAPS = 200
SL_MAX_GAP_SECS = 1800.0     # total gap audio listened per job (each gap is heard twice, padded)
SL_MAX_ONE_GAP = CHUNK_SECS - 2 * max(SL_PADS)   # 890 s: the 5 s slice stays within the 900 s piece size
_SL_PUNCT = str.maketrans({c: None for c in "!\"#$%&()*+,-./:;<=>?@[\\]^_`{|}~¡¿«»“”„…—–"})


def sl_key(token):
    """Normalised word: lower case, punctuation removed, apostrophes kept (curly ones made straight),
    accents kept. No filler list: "um" is a word."""
    return str(token or "").replace("’", "'").replace("‘", "'").lower().translate(_SL_PUNCT).strip()


def find_gaps(words, duration, min_gap=SL_GAP_MIN):
    """[{"kind", "start", "end", "at"}] on the audio clock: head (0 to the first start), between one word's end
    and the next word's start, tail (last end to the audio's end), each when at least min_gap seconds. "at"
    is the index in `words` of the word after the gap (len(words) for the tail): kept words go there."""
    out = []
    if not words:
        return out
    if words[0]["start"] >= min_gap:
        out.append({"kind": "head", "start": 0.0, "end": words[0]["start"], "at": 0})
    out += [{"kind": "inner", "start": a["end"], "end": b["start"], "at": i + 1}
            for i, (a, b) in enumerate(zip(words, words[1:])) if b["start"] - a["end"] >= min_gap]
    if duration - words[-1]["end"] >= min_gap:
        out.append({"kind": "tail", "start": words[-1]["end"], "end": round(duration, 3), "at": len(words)})
    return out


def plan_gaps(gaps, max_gaps=SL_MAX_GAPS, max_secs=SL_MAX_GAP_SECS, max_one=SL_MAX_ONE_GAP):
    """(gaps to listen to, in time order; skipped counts). A gap longer than max_one is skipped; then the
    SHORTEST gaps are taken first while at most max_gaps gaps and max_secs seconds of gap audio fit: the
    measured speech holes are 3 to 20 s, and in a recording full of music the long gaps are the music."""
    skipped = {"too_long": 0, "over_count": 0, "over_secs": 0}
    take, total = [], 0.0
    for g in sorted(gaps, key=lambda g: (g["end"] - g["start"], g["start"])):
        length = g["end"] - g["start"]
        if length > max_one:
            skipped["too_long"] += 1
        elif len(take) >= max_gaps:
            skipped["over_count"] += 1
        elif total + length > max_secs:
            skipped["over_secs"] += 1
        else:
            take.append(g)
            total += length
    return sorted(take, key=lambda g: g["start"]), skipped


def slice_span(gap, pad, duration):
    return max(0.0, gap["start"] - pad), min(duration, gap["end"] + pad)


def _drop_stacks(words):
    out, i = [], 0
    while i < len(words):
        j = i
        while j + 1 < len(words) and words[j + 1]["start"] == words[i]["start"]:
            j += 1
        if j - i + 1 < SL_STACK:
            out += words[i:j + 1]
        i = j + 1
    return out


def _confirmed(x, y):
    """Per word of x: in an equal block when x and y are aligned on sl_key (empty keys skipped)?"""
    import difflib

    kx, ky = [sl_key(w["w"]) for w in x], [sl_key(w["w"]) for w in y]
    xi, yi = [i for i, k in enumerate(kx) if k], [j for j, k in enumerate(ky) if k]
    ok = [False] * len(x)
    matcher = difflib.SequenceMatcher(None, [kx[i] for i in xi], [ky[j] for j in yi], autojunk=False)
    for tag, i1, i2, _j1, _j2 in matcher.get_opcodes():
        if tag == "equal":
            for i in range(i1, i2):
                ok[xi[i]] = True
    return ok


def keep_rule_d(gap, near, far, before, after):
    """Rule D. near/far: the 2 s and 5 s slices' words on the audio clock; before/after: the whole run's
    words either side of the gap (None at the head or tail). Returns (kept words, candidates, share).
    1 candidates: near's words starting in [start, end); 2 drop any run of SL_STACK+ consecutive
    candidates on one start time; 3 drop a candidate equal to before/after and starting within
    SL_ECHO_SECS of it; 4 align near's and far's FULL lists: if at least SL_SHARE of the remaining
    candidates are confirmed keep them all, else none. share is None when nothing remains."""
    cands = [w for w in near if gap["start"] <= w["start"] < gap["end"]]
    rest = _drop_stacks(cands)

    def echo(w, n):
        return n is not None and sl_key(w["w"]) != "" and sl_key(w["w"]) == sl_key(n["w"]) \
            and abs(w["start"] - n["start"]) <= SL_ECHO_SECS
    alive = {id(w) for w in rest if not (echo(w, before) or echo(w, after))}
    remaining = [w for w in near if id(w) in alive]
    if not remaining:
        return [], len(cands), None
    ok = _confirmed(near, far)
    share = sum(ok[i] for i, w in enumerate(near) if id(w) in alive) / len(remaining)
    return (remaining if share >= SL_SHARE else []), len(cands), round(share, 3)


def neighbours(words, gap):
    """The whole run's words just before and just after the gap (None at the head / tail)."""
    at = gap["at"]
    return (words[at - 1] if at > 0 else None), (words[at] if at < len(words) else None)


def merge_second_listen(words, segments, kept_by_gap):
    """(words, segments, dropped): each gap's kept words inserted at the gap's place in the word list (the
    whole run's own words are never reordered), with the same fields as every word; each gap's kept words one
    new segment, placed before the first whole-run segment starting at or after it. A kept word starting
    before the end of the run's word before the gap, or after the start of the word after it, is dropped
    and counted. Inputs are not changed; with nothing kept the output lists equal the inputs."""
    insert_words, insert_segs, dropped = {}, [], 0
    for gap, kept in kept_by_gap:
        before, after = neighbours(words, gap)
        ok = sorted((w for w in kept if (before is None or w["start"] >= before["end"])
                     and (after is None or w["start"] <= after["start"])), key=lambda w: w["start"])
        dropped += len(kept) - len(ok)
        if ok:
            insert_words[gap["at"]] = [{"w": w["w"], "start": w["start"], "end": w["end"], "score": None} for w in ok]
            insert_segs.append({"start": ok[0]["start"], "end": ok[-1]["end"], "text": " ".join(w["w"] for w in ok)})
    out_words = []
    for i in range(len(words) + 1):
        out_words += insert_words.get(i, [])
        if i < len(words):
            out_words.append(words[i])
    out_segs = list(segments)
    for seg in insert_segs:
        at = next((i for i, s in enumerate(out_segs) if s["start"] >= seg["start"]), len(out_segs))
        out_segs.insert(at, seg)
    return out_words, out_segs, dropped


def transcribe_slices(wav_path, slices, duration):
    """Each (start, end) cut frame-exact from the decoded 16 kHz mono WAV and transcribed ALONE with the same
    model call as the whole run; words moved onto the audio clock. A slice with no words gives []."""
    model = _get_model()
    out = []
    with wave.open(wav_path, "rb") as src:
        params, rate, total = src.getparams(), src.getframerate(), src.getnframes()
        for i, (start, end) in enumerate(slices):
            stop = max(start, min(end, duration))
            first, last = min(total, int(round(start * rate))), min(total, int(round(stop * rate)))
            words = []
            if last > first:
                path = os.path.join(os.path.dirname(wav_path), f"listen{i:03d}.wav")
                src.setpos(first)
                with wave.open(path, "wb") as dst:
                    dst.setparams(params)
                    dst.writeframes(src.readframes(last - first))
                try:
                    hyp = _first_hypothesis(model.transcribe([path], batch_size=1, timestamps=True, verbose=False))
                    _segs, wds = hypothesis_output(hyp)
                    words = _shift([], wds, first / float(rate))[1]
                except TranscribeError:
                    pass
                os.remove(path)
            out.append(words)
    return out


def second_listen(wav_path, duration, words, segments):
    """(words, segments, report). Raises on any error; the caller keeps the whole run's result then."""
    t0 = time.monotonic()
    found = find_gaps(words, duration)
    listen, skipped = plan_gaps(found)
    spans = [slice_span(g, pad, duration) for g in listen for pad in SL_PADS]
    heard = transcribe_slices(wav_path, spans, duration) if spans else []
    per_gap, kept_by_gap = [], []
    for i, g in enumerate(listen):
        near, far = heard[2 * i], heard[2 * i + 1]
        before, after = neighbours(words, g)
        kept, cands, share = keep_rule_d(g, near, far, before, after)
        kept_by_gap.append((g, kept))
        per_gap.append({"start": round(g["start"], 3), "end": round(g["end"], 3), "kind": g["kind"],
                        "candidates": cands, "confirmed_share": share, "words_kept": len(kept)})
    out_words, out_segs, dropped = merge_second_listen(words, segments, kept_by_gap)
    report = {"rule": "D", "gap_min_secs": SL_GAP_MIN, "pads_secs": list(SL_PADS),
              "gaps_found": len(found), "gaps_listened": len(listen), "gaps_skipped": sum(skipped.values()),
              "gaps_skipped_by": skipped, "gaps_kept": sum(1 for _g, k in kept_by_gap if k),
              "words_kept": len(out_words) - len(words), "words_dropped_by_order": dropped,
              "ms": int((time.monotonic() - t0) * 1000), "gaps": per_gap, "error": None}
    return out_words, out_segs, report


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


def with_second_listen(result, wav_path, duration, started):
    """The whole run's result with the second listen applied, as a NEW dict. It can never fail the job:
    on any error the whole run's result comes back unchanged apart from second_listen.error."""
    try:
        words, segments, report = second_listen(wav_path, duration, result["words"], result["segments"])
    except Exception as exc:  # noqa: BLE001 (the second listen must never fail a transcribed job)
        reason = exc.reason if isinstance(exc, TranscribeError) else type(exc).__name__
        return {**result, "second_listen": {"rule": "D", "error": str(reason)[:64]}}
    return {**result, "words": words, "segments": segments, "word_count": len(words),
            "segment_count": len(segments), "exec_ms": int((time.monotonic() - started) * 1000),
            "second_listen": report}


def run_transcribe(job_input):
    started = time.monotonic()
    tmp = None
    try:
        audio_url, language = validate_input(job_input)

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
        segments, words, settings, transcribe_ms = transcribe(wav_path)
        settings = {**settings, "language_source": "job", "device": _LOADED["device"],
                    "restored_from": "build-time extracted .nemo directory",
                    "model_revision": MODEL["revision"],
                    "peak_gpu_mem_mb": _gpu_peak_mb()}

        exec_ms = int((time.monotonic() - started) * 1000)
        result = {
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
        }
        result = with_second_listen(result, wav_path, duration, started)
        sl = result["second_listen"]
        log.info(
            "transcribed language=%s segments=%d words=%d pieces=%d audio_s=%.1f bytes=%d "
            "download_ms=%d transcribe_ms=%d exec_ms=%d peak_gpu_mb=%s",
            language, result["segment_count"], result["word_count"], settings["chunks"], duration, size,
            download_ms, transcribe_ms, result["exec_ms"], settings["peak_gpu_mem_mb"],
        )
        log.info("second_listen gaps_found=%s listened=%s skipped=%s kept_gaps=%s words_kept=%s ms=%s error=%s",
                 sl.get("gaps_found"), sl.get("gaps_listened"), sl.get("gaps_skipped"), sl.get("gaps_kept"),
                 sl.get("words_kept"), sl.get("ms"), sl.get("error"))
        return result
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
