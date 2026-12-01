"""PRODUCTION Parakeet handler (handler_parakeet.py) shape tests. NeMo, torch and the network are
faked; the model output the fake returns is REAL: tests/fixtures/parakeet_jfk_hypothesis.json is
NeMo 3.0.0's own Parakeet Hypothesis for samples/jfk.wav (copied from the trial record,
tag trial-final). ffmpeg is real where installed (one test), faked elsewhere."""

import contextlib
import io
import json
import logging
import os
import shutil
import sys
import tarfile
import types
import wave

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import download_models_parakeet  # noqa: E402
import handler_parakeet  # noqa: E402

SAMPLE = os.path.join(ROOT, "samples", "jfk.wav")
with open(os.path.join(ROOT, "tests", "fixtures", "parakeet_jfk_hypothesis.json")) as _fh:
    FIXTURE = json.load(_fh)
TOKENS = FIXTURE["full"]["text"].replace(",", " ").replace(".", " ").split()
URL = "https://example.test/sign/sermons/SECRET-TOKEN/jfk.wav"
JOB = {"mode": "transcribe", "audio_url": URL, "language": "en"}
# Every key a transcribe result carries (the trial images' v0.2.1 contract + detected_language),
# so the app reads trial and production results the same way.
RESULT_KEYS = {"transcribed", "reason", "engine", "engine_id", "model", "language", "detected_language",
               "segments", "words", "settings", "versions", "image_tag", "exec_ms", "download_ms",
               "segment_count", "word_count", "scored_count", "audio_secs", "words_synthesised",
               "transcribe_ms", "align_ms", "second_listen"}
FAILURE_KEYS = {"transcribed", "reason", "engine", "segments", "words", "model", "image_tag", "exec_ms"}
SETTINGS_KEYS = {"attention", "att_context", "self_attention_model", "att_context_size", "chunk_secs",
                 "chunk_cut_mode", "chunks", "chunk_cuts", "empty_chunks", "piece_peak_gpu_mb",
                 "piece_allocated_gpu_mb", "boost", "decoding_strategy", "loop_labels", "decoding", "timestamps",
                 "batch_size", "language_source", "device", "restored_from", "model_revision", "peak_gpu_mem_mb"}
ARCH = "sm_75 sm_80 sm_86 sm_90 sm_100 sm_120"


class FakeHyp:
    def __init__(self, text, timestamp):
        self.text, self.timestamp = text, timestamp


class FakeModel:
    def __init__(self, fake):
        self.fake = fake
        self.transcribe_calls, self.attention_calls = [], []
        self.cfg = types.SimpleNamespace(decoding=types.SimpleNamespace(strategy="greedy_batch"))
        self.decoding = types.SimpleNamespace(decoding=types.SimpleNamespace(decoding_computer=object()))

    def eval(self):
        return self

    def change_attention_model(self, self_attention_model, att_context_size):
        self.attention_calls.append((self_attention_model, list(att_context_size)))

    def transcribe(self, audio, batch_size=None, timestamps=None, verbose=None, **kw):
        self.transcribe_calls.append({"audio": audio, "batch_size": batch_size, "timestamps": timestamps,
                                      "verbose": verbose, **kw})
        assert os.path.exists(audio[0])
        hyp = FIXTURE["local256"]
        # NeMo's own INFO chatter can carry text; the handler must keep it out of the log.
        logging.getLogger("nemo_logger").info("decoded %s", hyp["text"])
        logging.getLogger("nemo_logger").warning("a warning with no text")
        if self.fake.mode == "raise":
            raise RuntimeError("CUDA out of memory")
        if self.fake.mode == "script":
            # fake.script(basename, wav seconds) -> [(word, start, end)] relative to the file, or raise
            with wave.open(audio[0], "rb") as w:
                secs = w.getnframes() / float(w.getframerate())
            got = self.fake.script(os.path.basename(audio[0]), secs)
            ws = [{"word": t, "start": a, "end": b} for t, a, b in got]
            seg = [{"segment": " ".join(t for t, _a, _b in got), "start": got[0][1], "end": got[-1][2]}] if got else []
            return [FakeHyp(" ".join(t for t, _a, _b in got), {"word": ws, "segment": seg})]
        if self.fake.mode == "no_words":
            return [FakeHyp(hyp["text"], {"word": [], "segment": hyp["timestamp"]["segment"]})]
        if self.fake.mode == "per_chunk":
            n = len(self.transcribe_calls) - 1
            if n == self.fake.silent_chunk:
                return [FakeHyp("", {"word": [], "segment": []})]
            ts = json.loads(json.dumps(hyp["timestamp"]))
            for w in ts["word"]:
                w["word"] = f"{w['word']}#{n}"
            return [FakeHyp(hyp["text"], ts)]
        return [FakeHyp(hyp["text"], json.loads(json.dumps(hyp["timestamp"])))]


class FakeNemo:
    """sys.modules entries for exactly what handler_parakeet imports from NeMo/torch."""

    def __init__(self):
        self.mode = "ok"
        self.silent_chunk = None
        self.script = None
        self.restores = []
        self.model = None
        self.nemo_levels = []
        fake = self

        class ASRModel:
            @staticmethod
            def restore_from(path, map_location=None, save_restore_connector=None):
                fake.restores.append({"path": path, "extracted": save_restore_connector.model_extracted_dir,
                                      "map_location": map_location})
                fake.model = FakeModel(fake)
                return fake.model

        class SaveRestoreConnector:
            model_extracted_dir = None

        nemo_logging = types.SimpleNamespace(setLevel=lambda level: fake.nemo_levels.append(level))
        self.modules = {
            "nemo": types.ModuleType("nemo"),
            "nemo.utils": types.SimpleNamespace(logging=nemo_logging),
            "nemo.collections": types.ModuleType("nemo.collections"),
            "nemo.collections.asr": types.ModuleType("nemo.collections.asr"),
            "nemo.collections.asr.models": types.SimpleNamespace(ASRModel=ASRModel),
            "nemo.core": types.ModuleType("nemo.core"),
            "nemo.core.connectors": types.ModuleType("nemo.core.connectors"),
            "nemo.core.connectors.save_restore_connector": types.SimpleNamespace(
                SaveRestoreConnector=SaveRestoreConnector),
            "torch": types.SimpleNamespace(
                cuda=types.SimpleNamespace(is_available=lambda: False, reset_peak_memory_stats=lambda: None,
                                           max_memory_allocated=lambda: 0, memory_allocated=lambda: 0),
                device=lambda name: name, version=types.SimpleNamespace(cuda="12.9"),
                _C=types.SimpleNamespace(_cuda_getArchFlags=lambda: ARCH)),
        }


class ListHandler(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


@pytest.fixture
def env(monkeypatch, tmp_path):
    fake = FakeNemo()
    for name, module in fake.modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(handler_parakeet, "_LOADED", {})
    monkeypatch.setattr(handler_parakeet, "MODEL_DIR", str(tmp_path / "models"))
    downloads = []

    def fake_download(url, dest):
        downloads.append(url)
        shutil.copyfile(SAMPLE, dest)
        return os.path.getsize(dest)

    monkeypatch.setattr(handler_parakeet, "_download", fake_download)

    def fake_decode(src, dest):
        shutil.copyfile(src, dest)
        return 11.0

    monkeypatch.setattr(handler_parakeet, "_decode", fake_decode)
    made = []
    real_mkdtemp = handler_parakeet.tempfile.mkdtemp

    def mkdtemp(**kw):
        d = real_mkdtemp(dir=tmp_path, **kw)
        made.append(d)
        return d

    monkeypatch.setattr(handler_parakeet.tempfile, "mkdtemp", mkdtemp)
    captured = ListHandler()
    loggers = [logging.getLogger(), handler_parakeet.log, logging.getLogger("nemo_logger")]
    saved = [(lg, lg.level) for lg in loggers + [logging.getLogger(n) for n in handler_parakeet.QUIET_LOGGERS]]
    for lg in loggers:
        lg.addHandler(captured)
    logging.getLogger("nemo_logger").setLevel(logging.INFO)  # NeMo's own level after its import
    yield types.SimpleNamespace(fake=fake, made=made, downloads=downloads, log=captured)
    for lg in loggers:
        lg.removeHandler(captured)
    for lg, level in saved:
        lg.setLevel(level)


def _job(**extra):
    return {"id": "t", "input": {**JOB, **extra}}


def test_fixture_is_real_nemo_output_at_local_256():
    assert FIXTURE["source"].startswith("NeMo 3.0.0, parakeet-tdt-0.6b-v3 @ 541d1f99c6")
    assert len(FIXTURE["local256"]["timestamp"]["word"]) == 22


# ── the locked contract ─────────────────────────────────────────────────────

@pytest.mark.parametrize("options", [
    {}, None, [], "x", {"chunk_secs": 900}, {"attention": "local"}, {"att_context": 256},
    {"boost": ["Genesis"]}, {"boost_alpha": 0.0}, {"beam_size": 1}, {"anything": True},
])
def test_a_job_carrying_any_options_key_is_refused_before_any_work(env, options):
    out = handler_parakeet.handler(_job(options=options))
    assert out["transcribed"] is False and out["reason"] == "options"
    assert set(out) == FAILURE_KEYS and out["image_tag"] == handler_parakeet.IMAGE_TAG
    assert env.downloads == [] and env.fake.restores == []          # nothing downloaded, no model loaded


@pytest.mark.parametrize("job_input, reason", [
    (None, "input"),
    ("transcribe", "input"),
    ({"audio_url": URL, "language": "en"}, "mode"),
    ({"mode": "align", "audio_url": URL, "language": "en"}, "mode"),
    ({"mode": "transcribe", "audio_url": "ftp://x.test/a.mp3", "language": "en"}, "input"),
    ({"mode": "transcribe", "audio_url": URL}, "input"),
    ({"mode": "transcribe", "audio_url": URL, "language": "fr"}, "language"),
    ({"mode": "transcribe", "audio_url": URL, "language": "en", "engine": "canary-1b-v2"}, "engine"),
    ({"mode": "transcribe", "audio_url": URL, "language": "en", "engine": "openai-whisper"}, "engine"),
    ({"mode": "transcribe", "audio_url": URL, "language": "en", "words": []}, "input"),    # an unknown key
    ({"mode": "transcribe", "audio_url": URL, "language": "en", "chunk_secs": 300}, "input"),
])
def test_anything_outside_the_contract_is_refused(env, job_input, reason):
    out = handler_parakeet.handler({"input": job_input})
    assert (out["transcribed"], out["reason"]) == (False, reason) and env.downloads == []


def test_the_engine_key_may_name_parakeet_and_language_is_case_insensitive(env):
    out = handler_parakeet.handler(_job(engine="parakeet-tdt-0.6b-v3", language="ES"))
    assert out["transcribed"] is True and out["language"] == "es"


def test_a_job_runs_the_fixed_setting_and_reports_it(env):
    out = handler_parakeet.handler(_job())
    assert out["transcribed"] is True and set(out) == RESULT_KEYS
    assert out["engine"] == out["model"] == "parakeet-tdt-0.6b-v3"
    assert out["engine_id"] == f"nemo/parakeet-tdt-0.6b-v3@{handler_parakeet.IMAGE_TAG}"
    assert out["detected_language"] is None and out["language"] == "en"
    st = out["settings"]
    assert set(st) == SETTINGS_KEYS
    assert (st["attention"], st["att_context"], st["att_context_size"]) == ("local", 256, [256, 256])
    assert (st["chunk_secs"], st["chunk_cut_mode"], st["boost"]) == (900, "quiet", "off")
    assert st["chunks"] == 1 and st["chunk_cuts"] == [] and st["empty_chunks"] == 0   # 11 s: one piece
    assert st["model_revision"] == handler_parakeet.MODEL["revision"] and st["language_source"] == "job"
    real = FIXTURE["local256"]["timestamp"]["word"]
    assert [w["w"] for w in out["words"]] == [w["word"] for w in real]
    assert all(w["score"] is None for w in out["words"]) and out["word_count"] == 22
    call = env.fake.model.transcribe_calls[0]
    assert call["timestamps"] is True and call["batch_size"] == 1 and call["verbose"] is False
    assert set(call) == {"audio", "batch_size", "timestamps", "verbose"}       # no boost, no language prompt
    assert env.downloads == [URL] and len(env.made) == 1 and not os.path.exists(env.made[0])


def test_versions_state_the_cuda_build_and_the_gpu_range(env):
    v = handler_parakeet.handler(_job())["versions"]
    assert v["cuda"] == "12.9" and v["cuda_arch"] == ARCH.split()
    assert "sm_120" in v["cuda_arch"] and "sm_70" not in v["cuda_arch"]
    assert v["gpu_support"] == "sm_75 to sm_120 (Turing to Blackwell); no V100 or older"


def test_the_model_is_restored_once_and_local_attention_set_once_per_worker(env):
    for _ in range(3):
        assert handler_parakeet.handler(_job())["transcribed"] is True
    root = handler_parakeet.MODEL_DIR
    assert [(r["path"], r["extracted"]) for r in env.fake.restores] == [
        (os.path.join(root, "parakeet-tdt-0.6b-v3"),) * 2]
    assert env.fake.model.attention_calls == [("rel_pos_local_attn", [256, 256])]


def test_a_long_input_is_cut_into_pieces_of_at_most_900_s_and_shifted_by_their_real_starts(env, monkeypatch,
                                                                                            tmp_path):
    """The real 900 s rule, on scaled-down numbers (5 s pieces of the 11 s jfk WAV)."""
    monkeypatch.setattr(handler_parakeet, "CHUNK_SECS", 5)
    env.fake.mode = "per_chunk"
    out = handler_parakeet.handler(_job())
    st = out["settings"]
    cuts = st["chunk_cuts"]
    assert st["chunks"] == len(cuts) + 1 >= 3 and cuts != [5.0, 10.0]   # quiet cuts, not multiples
    real = FIXTURE["local256"]["timestamp"]["word"]
    for n, offset in enumerate([0.0] + cuts):
        part = out["words"][n * 22:(n + 1) * 22]
        if not part:
            continue
        assert [w["start"] for w in part] == [round(w["start"] + offset, 3) for w in real]


def test_no_word_timings_is_a_failure_not_an_empty_transcript(env):
    env.fake.mode = "no_words"
    out = handler_parakeet.handler(_job())
    assert (out["transcribed"], out["reason"]) == (False, "timestamps")


def test_an_engine_error_is_caught_and_the_temp_dir_removed(env):
    env.fake.mode = "raise"
    out = handler_parakeet.handler(_job())
    assert (out["transcribed"], out["reason"]) == (False, "error") and set(out) == FAILURE_KEYS
    assert len(env.made) == 1 and not os.path.exists(env.made[0])


def test_no_transcript_text_or_url_reaches_any_log_on_the_production_path(env):
    assert handler_parakeet.handler(_job())["transcribed"] is True
    assert handler_parakeet.handler(_job(language="es"))["transcribed"] is True
    env.fake.mode = "raise"
    handler_parakeet.handler(_job())
    handler_parakeet.handler(_job(options={"boost": ["Genesis"]}))
    joined = "\n".join(env.log.messages)
    assert "transcribed language=en" in joined                            # the handler did log
    assert "a warning with no text" in joined                             # NeMo's WARNING still gets through
    lowered = joined.lower()
    leaked = [t for t in TOKENS if len(t) > 3 and t.lower() in lowered]
    # Short words are checked case-sensitively as whole words when capitalised (the handler's own
    # log lines are lower case, so "And" or "So" can only come from a transcript).
    import re
    leaked += [t for t in TOKENS if t[:1].isupper() and re.search(rf"\b{re.escape(t)}\b", joined)]
    assert leaked == [] and "SECRET-TOKEN" not in joined and "example.test" not in joined
    assert "genesis" not in lowered
    assert logging.getLogger("nemo_logger").level == logging.WARNING
    assert env.fake.nemo_levels and set(env.fake.nemo_levels) == {logging.WARNING}
    for name in handler_parakeet.QUIET_LOGGERS + ("urllib3",):
        assert logging.getLogger(name).level == logging.WARNING


def test_download_failure_reason(env, monkeypatch):
    def boom(url, dest):
        raise handler_parakeet.TranscribeError("download")

    monkeypatch.setattr(handler_parakeet, "_download", boom)
    assert handler_parakeet.handler(_job())["reason"] == "download"


def test_zero_length_audio_is_refused(env, monkeypatch):
    monkeypatch.setattr(handler_parakeet, "_decode", lambda src, dest: 0.0)
    assert handler_parakeet.handler(_job())["reason"] == "audio"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_real_ffmpeg_decode(tmp_path):
    out = tmp_path / "a.wav"
    secs = handler_parakeet._decode(SAMPLE, str(out))
    assert 10.9 < secs < 11.1
    with wave.open(str(out)) as w:
        assert (w.getnchannels(), w.getframerate(), w.getsampwidth()) == (1, 16000, 2)
    bad = tmp_path / "bad.mp3"
    bad.write_bytes(b"not audio at all")
    with pytest.raises(handler_parakeet.TranscribeError) as exc:
        handler_parakeet._decode(str(bad), str(tmp_path / "b.wav"))
    assert exc.value.reason == "audio"


# ── quiet cuts (the trial's nemo-v0.1.2 rule, unchanged) ─────────────────────

def _write_wav(path, secs, gaps=(), seed=7, amp=8000):
    import array
    import random
    rng = random.Random(seed)
    rate = 16000
    samples = array.array("h", (rng.randint(-amp, amp) for _ in range(int(round(secs * rate)))))
    for a, b in gaps:
        for i in range(int(a * rate), int(b * rate)):
            samples[i] = 0
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.tobytes())
    return str(path)


def _frames(path):
    with wave.open(path, "rb") as w:
        return w.readframes(w.getnframes())


def test_the_real_constants_are_the_measured_setting():
    p = handler_parakeet
    assert (p.CHUNK_SECS, p.ATT_CONTEXT, p.QUIET_SEARCH_SECS, p.QUIET_SPAN_SECS) == (900, 256, 20.0, 0.3)


def test_the_cut_lands_in_a_pause_and_the_pieces_rejoin_to_the_input(monkeypatch, tmp_path):
    monkeypatch.setattr(handler_parakeet, "QUIET_SEARCH_SECS", 4.0)
    wav = _write_wav(tmp_path / "a.wav", 25.3, gaps=[(7.0, 7.5), (15.0, 15.6)])
    out = tmp_path / "pieces"
    out.mkdir()
    pieces = handler_parakeet._cut_wav(wav, 10, str(out))
    cuts = [start for _, start in pieces[1:]]
    assert 7.15 <= cuts[0] <= 7.35 and 15.15 <= cuts[1] <= 15.45
    assert b"".join(_frames(p) for p, _ in pieces) == _frames(wav)
    assert max(len(_frames(p)) // 2 for p, _ in pieces) <= 10 * 16000


def test_audio_no_longer_than_a_piece_is_one_piece(tmp_path):
    wav = _write_wav(tmp_path / "a.wav", 10.0)
    out = tmp_path / "pieces"
    out.mkdir()
    pieces = handler_parakeet._cut_wav(wav, 10, str(out))
    assert [start for _, start in pieces] == [0.0] and _frames(pieces[0][0]) == _frames(wav)


# ── the image: Parakeet only, offline, its own lock ─────────────────────────

def _read(name):
    with open(os.path.join(ROOT, name)) as fh:
        return fh.read()


def test_dockerfile_builds_parakeet_only_offline_from_its_own_lock():
    text = _read("Dockerfile.parakeet")
    assert "WANDB_MODE=disabled" in text and "HF_HUB_OFFLINE=1" in text and "TRANSFORMERS_OFFLINE=1" in text
    assert text.index("download_models_parakeet.py\n") < text.index("HF_HUB_OFFLINE=1")
    assert "runpod/base:1.4.0-cuda1281-ubuntu2204@sha256:6a1a66d92c5a" in text
    assert "--no-deps -r /app/requirements-parakeet.txt && pip check" in text
    assert 'CMD ["python", "-u", "/app/handler_parakeet.py"]' in text
    assert "canary" not in text.lower() and "handler_nemo" not in text


def test_no_canary_model_in_the_production_image():
    for name in ("handler_parakeet.py", "download_models_parakeet.py", "Dockerfile.parakeet"):
        assert "canary-1b" not in _read(name).lower()                 # prose may say "no Canary"; no model id
    assert handler_parakeet.MODEL["repo"] == "nvidia/parakeet-tdt-0.6b-v3"


def test_lock_pins_torch_cu129_by_hash_without_nemos_cu12_extra():
    lines = [ln.strip() for ln in _read("requirements-parakeet.txt").splitlines()
             if ln.strip() and not ln.startswith("#")]
    assert "nemo-toolkit==3.0.0" in lines and "runpod==1.12.0" in lines
    (torch,) = [ln for ln in lines if ln.startswith("torch ") or ln.startswith("torch==") or ln.startswith("torch@")]
    assert torch.startswith("torch @ https://download.pytorch.org/whl/cu129/torch-2.12.1%2Bcu129-cp312-cp312-")
    assert "#sha256=" in torch and len(torch.split("#sha256=")[1]) == 64
    assert not [ln for ln in lines if "cu126" in ln]
    assert any(ln.startswith("numba-cuda==") for ln in lines)
    assert any(ln.startswith("cuda-python==12.") for ln in lines)
    assert all("==" in ln or ln.startswith("torch @ ") for ln in lines)


def _fake_nemo_archive(path, members):
    with tarfile.open(path, "w") as tar:
        for name in members:
            data = name.encode()
            info = tarfile.TarInfo("./" + name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def test_bake_checks_size_hash_and_members_then_drops_the_archive(tmp_path):
    src = tmp_path / "src.nemo"
    _fake_nemo_archive(src, ("model_config.yaml", "model_weights.ckpt"))
    pin = {"repo": "r/m", "file": "m.nemo", "revision": "abc", "size": src.stat().st_size,
           "sha256": download_models_parakeet._sha256(src), "members": ("model_config.yaml", "model_weights.ckpt")}
    calls = []

    def download(repo_id, filename, revision, local_dir):
        calls.append((repo_id, filename, revision))
        dest = os.path.join(local_dir, filename)
        shutil.copyfile(src, dest)
        return dest

    models = tmp_path / "models"
    models.mkdir()
    out = download_models_parakeet.bake("eng", pin, model_dir=str(models), download=download)
    assert calls == [("r/m", "m.nemo", "abc")]
    assert sorted(os.listdir(out)) == ["model_config.yaml", "model_weights.ckpt"]
    assert os.listdir(models) == ["eng"]
    for bad in ({"sha256": "0" * 64}, {"size": pin["size"] + 1}, {"members": ("model_config.yaml", "x.ckpt")}):
        with pytest.raises(AssertionError):
            download_models_parakeet.bake("eng", {**pin, **bad}, model_dir=str(models), download=download)


def test_the_bake_defaults_to_the_one_parakeet_pin():
    assert download_models_parakeet.bake.__defaults__[:2] == (handler_parakeet.ENGINE, handler_parakeet.MODEL)


# ── the second listen (v1.1.0, rule D; sermount-web docs/parakeet-second-listen-worker-brief.md) ──────

P = handler_parakeet


def W(t, a, b=None):
    return {"w": t, "start": a, "end": a + 0.3 if b is None else b, "score": None}


def test_v1_1_0_and_the_measured_constants():
    assert P.IMAGE_TAG == "parakeet-v1.1.0"
    assert (P.SL_GAP_MIN, P.SL_PADS, P.SL_STACK, P.SL_ECHO_SECS, P.SL_SHARE) == (3.0, (2.0, 5.0), 3, 0.3, 0.5)
    assert (P.SL_MAX_GAPS, P.SL_MAX_GAP_SECS, P.SL_MAX_ONE_GAP) == (200, 1800.0, 890)


def test_the_normaliser_is_the_simple_one_with_no_filler_list():
    assert [P.sl_key(t) for t in ("Hello,", "it’s", "¿Él?", "Um,", "mmm.", "--")] == \
        ["hello", "it's", "él", "um", "mmm", ""]


def test_find_gaps_takes_head_inner_and_tail_with_the_insert_place():
    words = [W("a", 3.5, 4.0), W("b", 4.2, 4.5), W("c", 9.0, 9.5)]
    gaps = P.find_gaps(words, 14.0)
    assert gaps == [{"kind": "head", "start": 0.0, "end": 3.5, "at": 0},
                    {"kind": "inner", "start": 4.5, "end": 9.0, "at": 2},
                    {"kind": "tail", "start": 9.5, "end": 14.0, "at": 3}]
    assert P.find_gaps([W("a", 2.9, 3.0), W("b", 5.9, 6.0)], 8.9) == []          # 2.9 s each: under 3 s
    assert P.find_gaps([], 100.0) == []


def test_plan_gaps_skips_the_too_long_then_takes_the_shortest_within_both_limits_in_time_order():
    g = lambda a, n: {"kind": "inner", "start": float(a), "end": float(a + n), "at": 0}
    gaps = [g(0, 10), g(100, 900), g(2000, 4), g(3000, 30), g(4000, 20)]
    take, skipped = P.plan_gaps(gaps, max_gaps=2, max_secs=45.0, max_one=890)
    assert [x["start"] for x in take] == [0.0, 2000.0]   # 900 too long; 4 and 10 taken; 20 and 30 over the count
    assert skipped == {"too_long": 1, "over_count": 2, "over_secs": 0}
    take, skipped = P.plan_gaps(gaps, max_gaps=3, max_secs=20.0, max_one=890)
    assert [x["start"] for x in take] == [0.0, 2000.0]   # 4 + 10 = 14 s; 20 and 30 would pass 20 s
    assert skipped == {"too_long": 1, "over_count": 0, "over_secs": 2}
    take, skipped = P.plan_gaps(gaps)
    assert len(take) == 4 and skipped == {"too_long": 1, "over_count": 0, "over_secs": 0}


def _d(near, far, before=None, after=None, gap=None):
    return P.keep_rule_d(gap or {"start": 10.0, "end": 15.0}, near, far, before, after)


def test_rule_d_step1_candidates_start_inside_the_gap():
    near = [W("out", 9.99), W("in", 10.0), W("last", 14.99), W("after", 15.0)]
    kept, cands, share = _d(near, list(near))
    assert [w["w"] for w in kept] == ["in", "last"] and cands == 2 and share == 1.0


def test_rule_d_step2_drops_a_stack_of_three_on_one_start():
    near = [W(t, 11.0) for t in ("then", "we're", "going")] + [W("real", 12.0)]
    assert [w["w"] for w in _d(near, list(near))[0]] == ["real"]
    pair = [W("a", 11.0), W("b", 11.0)]
    assert [w["w"] for w in _d(pair, list(pair))[0]] == ["a", "b"]


def test_rule_d_step3_drops_an_echo_of_the_neighbour_within_a_third_of_a_second():
    near = [W("real", 12.0), W("Submission", 14.75)]
    assert [w["w"] for w in _d(near, list(near), after=W("submission", 15.04))[0]] == ["real"]
    assert [w["w"] for w in _d(near, list(near), after=W("submission", 15.1))[0]] == ["real", "Submission"]
    assert [w["w"] for w in _d([W("That.", 10.05), W("real", 12.0)], [W("real", 12.0)],
                               before=W("that", 9.9))[0]] == ["real"]


def test_rule_d_step4_keeps_all_or_none_on_the_confirmed_share_of_the_full_lists():
    near = [W("x", 8.0), W("a", 11.0), W("b", 12.0), W("c", 13.0), W("d", 14.0)]
    kept, _c, share = _d(near, [W("x", 8.0), W("a", 11.0), W("b", 12.0)])
    assert share == 0.5 and [w["w"] for w in kept] == ["a", "b", "c", "d"]
    kept, _c, share = _d(near, [W("x", 8.0), W("a", 11.0)])
    assert share == 0.25 and kept == []
    assert _d([W("x", 8.0)], [W("x", 8.0)]) == ([], 0, None)


def test_rule_d_steps_run_in_order_dropped_words_do_not_count_toward_the_share():
    near = [W(t, 11.0) for t in ("p", "q", "r")] + [W("real", 12.0), W("You", 14.9)]
    far = [W("p", 11.0), W("q", 11.0), W("r", 11.0), W("You", 14.9)]
    assert _d(near, far, after=W("you", 15.0)) == ([], 5, 0.0)


def test_rule_d_keeps_fillers_both_listens_agree_on():
    assert [w["w"] for w in _d([W("um", 11.0)], [W("um", 11.0), W("Send", 13.0)])[0]] == ["um"]


def test_merge_inserts_at_the_gap_never_reorders_and_guards_the_order():
    words = [W("a", 1.0, 2.0), W("b", 6.0, 6.5), W("z", 0.5, 0.8)]       # deliberately out of order: kept as is
    segs = [{"start": 1.0, "end": 2.0, "text": "a"}, {"start": 6.0, "end": 6.5, "text": "b"}]
    gap = {"kind": "inner", "start": 2.0, "end": 6.0, "at": 1}
    out_w, out_s, dropped = P.merge_second_listen(words, segs, [(gap, [W("y", 3.0), W("x", 2.5), W("late", 6.2)])])
    assert [w["w"] for w in out_w] == ["a", "x", "y", "b", "z"] and dropped == 1
    assert out_s[1] == {"start": 2.5, "end": 3.3, "text": "x y"} and len(out_s) == 3
    assert set(out_w[1]) == {"w", "start", "end", "score"} and out_w[1]["score"] is None
    same_w, same_s, d0 = P.merge_second_listen(words, segs, [(gap, [])])
    assert same_w == words and same_s == segs and d0 == 0
    assert [w["w"] for w in words] == ["a", "b", "z"]                       # inputs untouched


def _script_job(env, monkeypatch, whole, slices, duration=11.0):
    """whole: the whole run's words; slices(name, secs) -> words for listenNNN.wav files."""
    env.fake.mode = "script"
    env.fake.script = lambda name, secs: whole if name.startswith("chunk") else slices(name, secs)
    monkeypatch.setattr(handler_parakeet, "_decode", lambda src, dest: (shutil.copyfile(src, dest), duration)[1])
    return handler_parakeet.handler(_job())


def test_a_skipped_stretch_is_heard_again_and_kept_in_place(env, monkeypatch):
    whole = [("And", 0.2, 0.5), ("so", 0.6, 0.9), ("country.", 5.0, 5.4), ("Ask", 5.6, 5.9), ("not.", 6.0, 6.3)]
    # gap 0.9-5.0: the 2 s slice is 0.0-7.0 and the 5 s slice 0.0-10.0, both starting at 0 on the audio clock
    def slices(name, secs):
        if name not in ("listen000.wav", "listen001.wav"):          # the tail gap's two slices hear nothing
            return []
        lost = [("my", 1.5, 1.8), ("fellow", 1.9, 2.3), ("Americans,", 2.4, 3.0)]
        return [("And", 0.2, 0.5), ("so,", 0.6, 0.9)] + lost + [("country.", 5.01, 5.4)]
    out = _script_job(env, monkeypatch, whole, slices)
    assert out["transcribed"] is True
    assert [w["w"] for w in out["words"]] == ["And", "so", "my", "fellow", "Americans,", "country.", "Ask", "not."]
    assert out["word_count"] == 8 and out["segment_count"] == 2
    assert [s["text"] for s in out["segments"]][1] == "my fellow Americans,"
    sl = out["second_listen"]
    assert (sl["gaps_found"], sl["gaps_listened"], sl["gaps_kept"], sl["words_kept"], sl["error"]) == (2, 2, 1, 3, None)
    g = sl["gaps"][0]
    assert (g["start"], g["end"], g["kind"], g["candidates"], g["confirmed_share"], g["words_kept"]) == \
        (0.9, 5.0, "inner", 3, 1.0, 3)
    assert sl["gaps"][1]["kind"] == "tail" and sl["gaps"][1]["words_kept"] == 0     # 6.3 to 11.0
    assert "my" not in json.dumps(sl) and "fellow" not in json.dumps(sl).lower()      # counts only, never text
    joined = "\n".join(env.log.messages).lower()
    assert "fellow" not in joined and "americans" not in joined and "second_listen gaps_found=2" in joined
    listens = [c["audio"][0] for c in env.fake.model.transcribe_calls if "listen" in c["audio"][0]]
    assert len(listens) == 4 and all(set(c) == {"audio", "batch_size", "timestamps", "verbose"}
                                     for c in env.fake.model.transcribe_calls)
    assert len(env.made) == 1 and not os.path.exists(env.made[0])


def test_the_slices_are_cut_padded_2_and_5_s_and_clamped(env, monkeypatch):
    whole = [("a", 0.2, 0.5), ("b", 5.0, 5.4), ("c", 10.6, 10.9)]
    seen = []

    def slices(name, secs):
        seen.append(round(secs, 2))
        return []
    out = _script_job(env, monkeypatch, whole, slices)
    # gap 0.5-5.0 -> 0.0-7.0 and 0.0-10.0; gap 5.4-10.6 -> 3.4-11.0 (clamped) and 0.4-11.0
    assert seen == [7.0, 10.0, 7.6, 10.6] and out["second_listen"]["gaps_kept"] == 0
    assert [w["w"] for w in out["words"]] == ["a", "b", "c"]


def test_a_gap_kept_by_nobody_leaves_the_whole_run_exactly_as_it_was(env, monkeypatch):
    whole = [("a", 0.2, 0.5), ("b", 5.0, 5.4)]
    out = _script_job(env, monkeypatch, whole, lambda n, s: [("then", 1.0, 1.1), ("we", 1.0, 1.1), ("go", 1.0, 1.1)])
    assert [(w["w"], w["start"]) for w in out["words"]] == [("a", 0.2), ("b", 5.0)]
    assert out["second_listen"]["words_kept"] == 0 and out["second_listen"]["gaps"][0]["candidates"] == 3


def test_it_can_never_fail_the_job_the_result_is_the_whole_runs_apart_from_the_error(env, monkeypatch):
    whole = [("a", 0.2, 0.5), ("b", 5.0, 5.4)]
    captured = []
    real = handler_parakeet.with_second_listen

    def spy(result, *args):
        captured.append(json.loads(json.dumps(result)))
        return real(result, *args)
    monkeypatch.setattr(handler_parakeet, "with_second_listen", spy)

    def boom(name, secs):
        raise RuntimeError("CUDA out of memory in a slice")
    out = _script_job(env, monkeypatch, whole, boom)
    assert out["transcribed"] is True and out["second_listen"] == {"rule": "D", "error": "RuntimeError"}
    rest = {k: v for k, v in out.items() if k != "second_listen"}
    assert json.dumps(rest, sort_keys=True) == json.dumps(captured[0], sort_keys=True)       # byte-equal
    env.fake.script = lambda name, secs: whole if name.startswith("chunk") else []
    for bad in ("find_gaps", "plan_gaps", "keep_rule_d", "merge_second_listen"):
        original = getattr(handler_parakeet, bad)
        setattr(handler_parakeet, bad, lambda *a, **k: 1 / 0)
        try:
            captured.clear()
            out = handler_parakeet.handler(_job())
        finally:
            setattr(handler_parakeet, bad, original)
        assert out["transcribed"] is True and out["second_listen"] == {"rule": "D", "error": "ZeroDivisionError"}
        assert {k: v for k, v in out.items() if k != "second_listen"} == captured[0]


def test_a_whole_run_failure_still_fails_as_before(env):
    env.fake.mode = "no_words"
    out = handler_parakeet.handler(_job())
    assert (out["transcribed"], out["reason"]) == (False, "timestamps") and "second_listen" not in out


def test_the_rule_and_the_gap_finder_import_no_torch_or_nemo():
    import ast
    tree = ast.parse(_read("handler_parakeet.py"))
    pure = {"sl_key", "find_gaps", "plan_gaps", "slice_span", "_drop_stacks", "_confirmed", "keep_rule_d",
            "neighbours", "merge_second_listen"}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in pure:
            names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
            mods = {a.name for n in ast.walk(node) if isinstance(n, (ast.Import, ast.ImportFrom))
                    for a in n.names} | {n.module for n in ast.walk(node) if isinstance(n, ast.ImportFrom)}
            assert not ({"torch", "nemo", "_get_model", "open", "wave"} & (names | mods)), node.name
