"""PRODUCTION decoder handler (handler_decoder.py) shape tests. openai-whisper, torch and the
network are faked; every model output used is REAL:
- tests/fixtures/openai_whisper_jfk_result.json: openai-whisper 20250625's own transcribe() result
  for samples/jfk.wav on large-v2.pt (made in the trial image, see its "source").
- tests/fixtures/decoder_s44_shape.json / decoder_s38_shape.json: the bake-off's committed raw
  decoder outputs for staging sermons 44 and 38 (sermount-web docs/bake-off/raw/<id>/
  openai-whisper-v2.json), text removed by a recorded script: words keep start/end/score, a
  segment keeps its text only when it has no letter or digit.
"""

import dataclasses
import io
import json
import logging
import os
import shutil
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import download_models_decoder  # noqa: E402
import handler_decoder  # noqa: E402

FIX = os.path.join(ROOT, "tests", "fixtures")
with open(os.path.join(FIX, "openai_whisper_jfk_result.json")) as _fh:
    JFK = json.load(_fh)
TOKENS = JFK["text"].replace(",", " ").replace(".", " ").split()
URL = "https://example.test/sign/sermons/SECRET-TOKEN/jfk.wav"
JOB = {"mode": "transcribe", "audio_url": URL, "language": "en"}
RESULT_KEYS = {"transcribed", "reason", "engine", "engine_id", "model", "language", "detected_language",
               "segments", "words", "stacked", "wordless_segments", "settings", "versions", "image_tag", "exec_ms",
               "download_ms", "segment_count", "word_count", "scored_count", "audio_secs", "words_synthesised",
               "transcribe_ms", "align_ms"}
FAILURE_KEYS = {"transcribed", "reason", "engine", "segments", "words", "model", "image_tag", "exec_ms"}
ARCH = "sm_70 sm_75 sm_80 sm_86 sm_90 sm_100 sm_120"


def _shape(name):
    with open(os.path.join(FIX, f"decoder_{name}_shape.json")) as fh:
        d = json.load(fh)
    words = [{"w": "x", "start": s, "end": e, "score": sc} for s, e, sc in d["words"]]
    segments = [{"start": s, "end": e, "text": t} for s, e, t in d["segments"]]
    return d, words, segments


class FakeModel:
    def __init__(self, fake):
        self.fake = fake
        self.transcribe_calls, self.heads = [], []

    def set_alignment_heads(self, heads):
        self.heads.append(heads)

    def transcribe(self, audio, **kw):
        self.transcribe_calls.append(kw)
        logging.getLogger("whisper").info("decoded %s", JFK["text"])           # chatter with text
        if self.fake.mode == "raise":
            raise RuntimeError("CUDA out of memory")
        if self.fake.mode == "no_words":
            return {"text": "", "segments": [{**JFK["segments"][0], "words": []}]}
        return json.loads(json.dumps({"text": JFK["text"], "segments": JFK["segments"]}))


@dataclasses.dataclass
class DecodingOptions:  # openai-whisper 20250625's defaults for the two fields read
    beam_size: object = None
    best_of: object = None


def _fake_transcribe(model, audio, *, verbose=None, temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                     compression_ratio_threshold=2.4, logprob_threshold=-1.0, no_speech_threshold=0.6,
                     condition_on_previous_text=True, initial_prompt=None, carry_initial_prompt=False,
                     word_timestamps=False, prepend_punctuations="", append_punctuations="",
                     clip_timestamps="0", hallucination_silence_threshold=None, **decode_options):
    """openai-whisper 20250625's transcribe signature (the defaults the trial recorded)."""


class FakeWhisper:
    def __init__(self):
        self.mode = "ok"
        self.loads = []
        self.model = None
        fake = self

        def load_model(path, device=None):
            fake.loads.append((path, device))
            fake.model = FakeModel(fake)
            return fake.model

        def load_audio(path):
            if fake.mode == "bad_audio":
                raise RuntimeError("ffmpeg failed")
            return [0.0] * (16000 * 11)

        self.module = types.SimpleNamespace(
            load_model=load_model, _ALIGNMENT_HEADS={"large-v2": b"heads-v2"},
            audio=types.SimpleNamespace(load_audio=load_audio),
            transcribe=_fake_transcribe, DecodingOptions=DecodingOptions)
        self.torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: False), version=types.SimpleNamespace(cuda="12.8"),
            _C=types.SimpleNamespace(_cuda_getArchFlags=lambda: ARCH))


class ListHandler(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


@pytest.fixture
def env(monkeypatch, tmp_path):
    fake = FakeWhisper()
    monkeypatch.setitem(sys.modules, "whisper", fake.module)
    monkeypatch.setitem(sys.modules, "torch", fake.torch)
    monkeypatch.setattr(handler_decoder, "_LOADED", {})
    downloads = []

    def fake_download(url, dest):
        downloads.append(url)
        with open(dest, "wb") as fh:
            fh.write(b"audio")
        return 5

    monkeypatch.setattr(handler_decoder, "_download", fake_download)
    made = []
    real_mkdtemp = handler_decoder.tempfile.mkdtemp

    def mkdtemp(**kw):
        d = real_mkdtemp(dir=tmp_path, **kw)
        made.append(d)
        return d

    monkeypatch.setattr(handler_decoder.tempfile, "mkdtemp", mkdtemp)
    captured = ListHandler()
    loggers = [logging.getLogger(), handler_decoder.log, logging.getLogger("whisper")]
    saved = [(lg, lg.level) for lg in loggers]
    for lg in loggers:
        lg.addHandler(captured)
    logging.getLogger("whisper").setLevel(logging.INFO)
    yield types.SimpleNamespace(fake=fake, made=made, downloads=downloads, log=captured)
    for lg in loggers:
        lg.removeHandler(captured)
    for lg, level in saved:
        lg.setLevel(level)


def _job(**extra):
    return {"id": "t", "input": {**JOB, **extra}}


def test_the_jfk_fixture_is_real_decoder_output():
    assert JFK["source"].startswith("openai-whisper 20250625, large-v2.pt")
    assert sum(len(s["words"]) for s in JFK["segments"]) == 22


# ── the locked contract ─────────────────────────────────────────────────────

@pytest.mark.parametrize("options", [
    {}, None, [], "x", {"beam_size": 5}, {"best_of": 5}, {"condition_on_previous_text": False},
    {"model": "large-v2"}, {"temperature": 0}, {"anything": True},
])
def test_a_job_carrying_any_options_key_is_refused_before_any_work(env, options):
    out = handler_decoder.handler(_job(options=options))
    assert out["transcribed"] is False and out["reason"] == "options"
    assert set(out) == FAILURE_KEYS and out["image_tag"] == handler_decoder.IMAGE_TAG
    assert env.downloads == [] and env.fake.loads == []                   # nothing downloaded, no model loaded


@pytest.mark.parametrize("job_input, reason", [
    (None, "input"),
    ({"audio_url": URL, "language": "en"}, "mode"),
    ({"mode": "align", "audio_url": URL, "language": "en"}, "mode"),
    ({"mode": "transcribe", "audio_url": "ftp://x.test/a.mp3", "language": "en"}, "input"),
    ({"mode": "transcribe", "audio_url": URL}, "input"),
    ({"mode": "transcribe", "audio_url": URL, "language": "fr"}, "language"),
    ({"mode": "transcribe", "audio_url": URL, "language": "en", "engine": "whisperx"}, "engine"),
    ({"mode": "transcribe", "audio_url": URL, "language": "en", "engine": "faster-whisper"}, "engine"),
    ({"mode": "transcribe", "audio_url": URL, "language": "en", "model": "large-v3"}, "input"),
    ({"mode": "transcribe", "audio_url": URL, "language": "en", "words": []}, "input"),
])
def test_anything_outside_the_contract_is_refused(env, job_input, reason):
    out = handler_decoder.handler({"input": job_input})
    assert (out["transcribed"], out["reason"]) == (False, reason) and env.downloads == []


def test_a_job_runs_the_reference_decoder_with_the_package_defaults(env):
    out = handler_decoder.handler(_job(engine="openai-whisper", language="ES"))
    assert out["transcribed"] is True and set(out) == RESULT_KEYS
    assert (out["engine"], out["model"], out["language"]) == ("openai-whisper", "large-v2", "es")
    assert out["engine_id"] == f"openai-whisper/large-v2@{handler_decoder.IMAGE_TAG}"
    assert out["detected_language"] is None
    (call,) = env.fake.model.transcribe_calls
    assert call == {"language": "es", "task": "transcribe", "word_timestamps": True,
                    "condition_on_previous_text": True, "verbose": None}           # no beam_size, no best_of
    st = out["settings"]
    assert (st["path"], st["model"], st["beam_size"], st["best_of"]) == ("reference", "large-v2", None, None)
    assert st["condition_on_previous_text"] is True and st["temperature"] == [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    assert (st["compression_ratio_threshold"], st["logprob_threshold"], st["no_speech_threshold"]) == (2.4, -1.0, 0.6)
    assert st["alignment_heads"] == "large-v2 (set explicitly)" and st["fp16"] is False
    assert st["fallback_segments"] == 0 and st["vad"] == "none"
    assert [w["w"] for w in out["words"]] == [w["word"].strip() for w in JFK["segments"][0]["words"]]
    assert all(isinstance(w["score"], float) for w in out["words"]) and out["scored_count"] == 22
    assert out["stacked"] == [] and out["wordless_segments"] == []
    assert env.downloads == [URL] and len(env.made) == 1 and not os.path.exists(env.made[0])


def test_the_model_loads_once_with_large_v2_alignment_heads(env):
    for _ in range(3):
        assert handler_decoder.handler(_job())["transcribed"] is True
    assert env.fake.loads == [(handler_decoder.MODEL_PATH, "cpu")]
    assert env.fake.model.heads == [b"heads-v2"]


def test_versions_state_the_cuda_build_and_the_gpu_range(env):
    v = handler_decoder.handler(_job())["versions"]
    assert v["cuda"] == "12.8" and v["cuda_arch"] == ARCH.split() and "sm_120" in v["cuda_arch"]
    assert v["gpu_support"] == "sm_70 to sm_120 (Volta to Blackwell)"


# ── stacked and wordless_segments, on the bake-off's real outputs ───────────

def test_stacked_finds_exactly_the_two_known_events_on_sermon_44():
    d, words, segments = _shape("s44")
    assert d["source"].startswith("sermount-web docs/bake-off/raw/s44/openai-whisper-v2.json")
    assert len(words) == 2736
    assert handler_decoder.stacked_events(words) == [
        {"start": 359.76, "words": 7, "min_score": 0.0},           # 5:59.76
        {"start": 582.64, "words": 9, "min_score": 0.005},         # 9:42.64
    ]
    assert handler_decoder.wordless_segments(segments) == []


def test_wordless_segments_finds_the_20_dot_segments_on_sermon_38():
    d, words, segments = _shape("s38")
    assert len(words) == 11622 and len(segments) == 1213
    wl = handler_decoder.wordless_segments(segments)
    assert len(wl) == 20
    run = [s for s in wl if 30 * 60 + 43 <= s["start"] <= 31 * 60 + 17.2]
    singles = [s for s in wl if s not in run]
    assert len(run) == 18 and run[0]["start"] == 1843.08 and run[-1]["end"] == 1877.16   # 30:43.08 .. 31:17.16
    assert [s["start"] for s in singles] == [1595.78, 1824.64]                            # 26:35.78, 30:24.64
    assert handler_decoder.stacked_events(words) == []


def _w(start, score):
    return {"w": "x", "start": start, "end": start + 0.1, "score": score}


@pytest.mark.parametrize("words, expected", [
    ([_w(1.0, 0.3), _w(1.0, 0.2)], [{"start": 1.0, "words": 2, "min_score": 0.2}]),
    ([_w(1.0, 0.3), _w(1.0, 0.9), _w(1.0, 0.2)], []),                 # low words not consecutive
    ([_w(1.0, 0.3), _w(1.1, 0.2)], []),                               # no shared start
    ([_w(1.0, 0.4), _w(1.0, 0.39)], []),                              # 0.4 is not under 0.4
    ([_w(1.0, None), _w(1.0, None)], []),                             # no score is not a low score
    ([_w(1.0, 0.9), _w(1.0, 0.1), _w(1.0, 0.0), _w(2.0, 0.1)], [{"start": 1.0, "words": 3, "min_score": 0.0}]),
])
def test_the_stacked_rule(words, expected):
    assert handler_decoder.stacked_events(words) == expected


@pytest.mark.parametrize("text, wordless", [
    ("...", True), ("♪ ♪", True), ("— —", True), ("¿?", True),
    ("¿Sí?", False), ("Amén.", False), ("1", False), ("Juan 3:16", False), ("x...", False),
])
def test_the_wordless_rule_counts_letters_and_digits_in_any_script(text, wordless):
    seg = {"start": 1.0, "end": 2.0, "text": text}
    assert (handler_decoder.wordless_segments([seg]) == [{"start": 1.0, "end": 2.0}]) is wordless


# ── failures and the logs ───────────────────────────────────────────────────

def test_no_word_timings_is_a_failure_not_an_empty_transcript(env):
    env.fake.mode = "no_words"
    out = handler_decoder.handler(_job())
    assert (out["transcribed"], out["reason"]) == (False, "timestamps")


def test_bad_audio_and_engine_errors_are_reasons_and_the_temp_dir_goes(env):
    env.fake.mode = "bad_audio"
    assert handler_decoder.handler(_job())["reason"] == "audio"
    env.fake.mode = "raise"
    out = handler_decoder.handler(_job())
    assert (out["transcribed"], out["reason"]) == (False, "error") and set(out) == FAILURE_KEYS
    assert env.made and not any(os.path.exists(d) for d in env.made)


def test_download_failure_reason(env, monkeypatch):
    def boom(url, dest):
        raise handler_decoder.TranscribeError("download")

    monkeypatch.setattr(handler_decoder, "_download", boom)
    assert handler_decoder.handler(_job())["reason"] == "download"


def test_no_transcript_text_or_url_reaches_any_log_on_the_production_path(env):
    import re
    assert handler_decoder.handler(_job())["transcribed"] is True
    assert handler_decoder.handler(_job(language="es"))["transcribed"] is True
    env.fake.mode = "raise"
    handler_decoder.handler(_job())
    handler_decoder.handler(_job(options={"initial_prompt": "Genesis"}))
    joined = "\n".join(env.log.messages)
    own = [m for m in env.log.messages if not m.startswith("decoded ")]          # the fake package's chatter aside
    own_joined = "\n".join(own)
    assert "transcribed language=en" in own_joined and "stacked=0 wordless_segments=0" in own_joined
    lowered = own_joined.lower()
    leaked = [t for t in TOKENS if len(t) > 3 and t.lower() in lowered]
    leaked += [t for t in TOKENS if t[:1].isupper() and re.search(rf"\b{re.escape(t)}\b", own_joined)]
    assert leaked == [] and "SECRET-TOKEN" not in joined and "example.test" not in joined
    assert "genesis" not in joined.lower()
    assert logging.getLogger("urllib3").level == logging.WARNING


# ── the image: decoder only, its own slim lock ───────────────────────────────

def _read(name):
    with open(os.path.join(ROOT, name)) as fh:
        return fh.read()


def test_dockerfile_builds_the_decoder_only_from_its_own_lock():
    text = _read("Dockerfile.decoder")
    assert "runpod/base:1.4.0-cuda1281-ubuntu2204@sha256:6a1a66d92c5a" in text
    assert "python3.11 -m venv" in text and "--no-deps -r /app/requirements-decoder.txt && pip check" in text
    assert text.index("download_models_decoder.py\n") < text.index("HF_HUB_OFFLINE=1")
    assert 'CMD ["python", "-u", "/app/handler_decoder.py"]' in text
    for other in ("whisperx", "faster", "nltk", "requirements.txt"):
        assert other not in text.replace("requirements-decoder.txt", "")


def test_the_lock_is_the_measured_decoder_stack_and_nothing_else():
    lines = {ln.split("==")[0].lower().replace("_", "-"): ln.split("==")[1]
             for ln in _read("requirements-decoder.txt").splitlines() if "==" in ln and not ln.startswith("#")}
    assert (lines["openai-whisper"], lines["torch"], lines["triton"], lines["numba"]) == \
        ("20250625", "2.8.0", "3.4.0", "0.68.1")
    assert (lines["numpy"], lines["tiktoken"], lines["regex"], lines["runpod"]) == \
        ("2.4.6", "0.14.0", "2026.9.29", "1.12.0")
    for absent in ("whisperx", "faster-whisper", "ctranslate2", "transformers", "nltk", "av",
                   "pyannote-audio", "torchaudio", "nemo-toolkit"):
        assert absent not in lines, absent


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def test_bake_checks_size_and_hash_and_leaves_no_partial(tmp_path):
    data = b"weights" * 1000
    import hashlib
    pin = {"url": "https://cdn.test/large-v2.pt", "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    calls = []

    def opener(url, timeout=None):
        calls.append(url)
        return _Resp(data)

    path = str(tmp_path / "openai-whisper" / "large-v2.pt")
    assert download_models_decoder.bake(pin, path, opener) == path
    assert calls == [pin["url"]] and open(path, "rb").read() == data
    for bad in ({"sha256": "0" * 64}, {"size": len(data) + 1}):
        other = str(tmp_path / "b" / "large-v2.pt")
        with pytest.raises(AssertionError):
            download_models_decoder.bake({**pin, **bad}, other, opener)
        assert os.listdir(os.path.dirname(other)) == []                    # no partial, no file


def test_the_bake_defaults_to_the_one_pin():
    assert download_models_decoder.bake.__defaults__[:2] == (handler_decoder.MODEL, handler_decoder.MODEL_PATH)
    assert handler_decoder.MODEL["url"].endswith(f"/{handler_decoder.MODEL['sha256']}/large-v2.pt")
