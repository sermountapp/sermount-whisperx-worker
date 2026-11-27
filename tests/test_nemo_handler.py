"""NeMo trial handler shape tests. NeMo, torch, omegaconf and the network are faked; the
model output the fakes return is REAL: tests/fixtures/parakeet_jfk_hypothesis.json is NeMo
3.0.0's own Parakeet Hypothesis for samples/jfk.wav (README, "NeMo trial image"). ffmpeg is
real where installed (one test), faked elsewhere."""

import contextlib
import json
import logging
import os
import shutil
import sys
import tarfile
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import download_models_nemo  # noqa: E402
import handler_nemo  # noqa: E402

SAMPLE = os.path.join(ROOT, "samples", "jfk.wav")
with open(os.path.join(ROOT, "tests", "fixtures", "parakeet_jfk_hypothesis.json")) as _fh:
    FIXTURE = json.load(_fh)
TOKENS = FIXTURE["full"]["text"].replace(",", " ").replace(".", " ").split()
URL = "https://example.test/sign/sermons/SECRET-TOKEN/jfk.wav"

# Every key a v0.2.1 transcribe result carries on the sequential path (handler.py
# run_transcribe + transcribe_faster_whisper stats), plus detected_language. A NeMo
# result must carry exactly these, so the bake-off script reads both images the same way.
V021_KEYS = {"transcribed", "reason", "engine", "engine_id", "model", "language", "segments", "words",
             "settings", "versions", "image_tag", "exec_ms", "download_ms", "segment_count", "word_count",
             "scored_count", "audio_secs", "words_synthesised", "transcribe_ms", "align_ms"}
FAILURE_KEYS = {"transcribed", "reason", "engine", "segments", "words", "model", "image_tag", "exec_ms"}


class FakeHyp:
    def __init__(self, text, timestamp):
        self.text, self.timestamp = text, timestamp


class FakeModel:
    def __init__(self, engine, fake):
        self.engine, self.fake = engine, fake
        self.transcribe_calls, self.attention_calls, self.decoding_calls = [], [], []
        self.cfg = types.SimpleNamespace(decoding=types.SimpleNamespace(beam=types.SimpleNamespace(beam_size=1)))
        if engine == "canary-1b-v2" and fake.timestamp_model:
            self.timestamps_asr_model = object()
        else:
            self.timestamps_asr_model = None

    def eval(self):
        return self

    def change_attention_model(self, self_attention_model, att_context_size):
        self.attention_calls.append((self_attention_model, list(att_context_size)))

    def change_decoding_strategy(self, cfg):
        self.decoding_calls.append(cfg.beam.beam_size)

    def transcribe(self, audio, batch_size=None, timestamps=None, verbose=None, **prompt):
        self.transcribe_calls.append({"audio": audio, "batch_size": batch_size, "timestamps": timestamps,
                                      "verbose": verbose, **prompt})
        assert os.path.exists(audio[0])
        hyp = FIXTURE["full"]
        # NeMo's own INFO chatter can carry text; the handler must keep it out of the log.
        logging.getLogger("nemo_logger").info("decoded %s", hyp["text"])
        logging.getLogger("nemo_logger").warning("a warning with no text")
        if self.fake.mode == "raise":
            raise RuntimeError("CUDA out of memory")
        if self.fake.mode == "no_words":
            return [FakeHyp(hyp["text"], {"word": [], "segment": hyp["timestamp"]["segment"]})]
        if self.fake.mode == "no_segments":
            return [FakeHyp(hyp["text"], {"word": hyp["timestamp"]["word"], "segment": []})]
        if self.fake.mode == "no_segment_key":
            return [FakeHyp(hyp["text"], {"word": hyp["timestamp"]["word"]})]
        if self.fake.mode == "no_timestamp":
            return [FakeHyp(hyp["text"], [])]
        if self.fake.mode == "empty":
            return []
        return [FakeHyp(hyp["text"], json.loads(json.dumps(hyp["timestamp"])))]


class FakeNemo:
    """sys.modules entries for exactly what handler_nemo imports from NeMo/torch/omegaconf."""

    def __init__(self):
        self.mode = "ok"
        self.timestamp_model = True
        self.restores = []
        self.models = {}
        self.nemo_levels = []
        fake = self

        class ASRModel:
            @staticmethod
            def restore_from(path, map_location=None, save_restore_connector=None):
                fake.restores.append({"path": path, "extracted": save_restore_connector.model_extracted_dir,
                                      "map_location": map_location})
                engine = os.path.basename(path)
                fake.models[engine] = FakeModel(engine, fake)
                return fake.models[engine]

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
                                           max_memory_allocated=lambda: 0),
                device=lambda name: name, version=types.SimpleNamespace(cuda=None)),
            "omegaconf": types.SimpleNamespace(open_dict=lambda cfg: contextlib.nullcontext(cfg)),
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
    monkeypatch.setattr(handler_nemo, "_ENGINES", {})
    monkeypatch.setattr(handler_nemo, "MODEL_DIR", str(tmp_path / "models"))
    downloads = []

    def fake_download(url, dest):
        downloads.append(url)
        shutil.copyfile(SAMPLE, dest)
        return os.path.getsize(dest)

    monkeypatch.setattr(handler_nemo, "_download", fake_download)
    decodes = []

    def fake_decode(src, dest):
        decodes.append(src)
        shutil.copyfile(src, dest)
        return 11.0

    monkeypatch.setattr(handler_nemo, "_decode", fake_decode)
    made = []
    real_mkdtemp = handler_nemo.tempfile.mkdtemp

    def mkdtemp(**kw):
        d = real_mkdtemp(dir=tmp_path, **kw)
        made.append(d)
        return d

    monkeypatch.setattr(handler_nemo.tempfile, "mkdtemp", mkdtemp)
    # Capture every record on every logger involved, whatever its level or propagation.
    captured = ListHandler()
    loggers = [logging.getLogger(), handler_nemo.log, logging.getLogger("nemo_logger")]
    saved = [(lg, lg.level) for lg in loggers + [logging.getLogger(n) for n in handler_nemo.QUIET_LOGGERS]]
    for lg in loggers:
        lg.addHandler(captured)
    logging.getLogger("nemo_logger").setLevel(logging.INFO)  # NeMo's own level after its import
    yield types.SimpleNamespace(fake=fake, made=made, downloads=downloads, decodes=decodes, log=captured)
    for lg in loggers:
        lg.removeHandler(captured)
    for lg, level in saved:
        lg.setLevel(level)


def _job(engine="parakeet-tdt-0.6b-v3", **extra):
    job_input = {"mode": "transcribe", "engine": engine, "language": "en", "audio_url": URL}
    job_input.update(extra)
    return {"id": "t", "input": job_input}


def test_fixture_is_real_nemo_output():
    assert FIXTURE["source"].startswith("NeMo 3.0.0, parakeet-tdt-0.6b-v3 @ 541d1f99c6")
    words = FIXTURE["full"]["timestamp"]["word"]
    assert len(words) == 22 and set(words[0]) == {"word", "start", "end", "start_offset", "end_offset"}
    assert FIXTURE["full"]["timestamp"] == FIXTURE["local256"]["timestamp"]


@pytest.mark.parametrize("job_input, reason", [
    (None, "input"),
    ({"audio_url": "https://x.test/a.mp3", "language": "en", "words": []}, "mode"),  # an align job
    ({"mode": "align", "audio_url": "https://x.test/a.mp3", "language": "en"}, "mode"),
    ({"mode": "transcribe", "audio_url": "ftp://x.test/a.mp3", "language": "en",
      "engine": "canary-1b-v2"}, "input"),
    ({"mode": "transcribe", "audio_url": "https://x.test/a.mp3", "engine": "canary-1b-v2"}, "input"),
    ({"mode": "transcribe", "audio_url": "https://x.test/a.mp3", "language": "fr",
      "engine": "canary-1b-v2"}, "language"),
    ({"mode": "transcribe", "audio_url": "https://x.test/a.mp3", "language": "en", "engine": "whisperx"}, "engine"),
    ({"mode": "transcribe", "audio_url": "https://x.test/a.mp3", "language": "en",
      "engine": "canary-1b-v2", "options": ["beam_size"]}, "input"),  # [] is "no options", as in v0.2.1
    ({"mode": "transcribe", "audio_url": "https://x.test/a.mp3", "language": "en",
      "engine": "canary-1b-v2", "options": {"beam_size": 6}}, "options"),
    ({"mode": "transcribe", "audio_url": "https://x.test/a.mp3", "language": "en",
      "engine": "canary-1b-v2", "options": {"beam_size": 2.5}}, "options"),
    ({"mode": "transcribe", "audio_url": "https://x.test/a.mp3", "language": "en",
      "engine": "canary-1b-v2", "options": {"beam_size": True}}, "options"),  # bool is not an int here
    ({"mode": "transcribe", "audio_url": "https://x.test/a.mp3", "language": "en",
      "engine": "canary-1b-v2", "options": {"attention": "local"}}, "options"),  # parakeet's option
    ({"mode": "transcribe", "audio_url": "https://x.test/a.mp3", "language": "en",
      "engine": "parakeet-tdt-0.6b-v3", "options": {"attention": "sliding"}}, "options"),
    ({"mode": "transcribe", "audio_url": "https://x.test/a.mp3", "language": "en",
      "engine": "parakeet-tdt-0.6b-v3", "options": {"att_context": 32}}, "options"),
    ({"mode": "transcribe", "audio_url": "https://x.test/a.mp3", "language": "en",
      "engine": "parakeet-tdt-0.6b-v3", "options": {"att_context": True}}, "options"),
    ({"mode": "transcribe", "audio_url": "https://x.test/a.mp3", "language": "en",
      "engine": "parakeet-tdt-0.6b-v3", "options": {"beam_size": 2}}, "options"),  # canary's option
])
def test_invalid_input_is_refused_before_any_work(env, job_input, reason):
    out = handler_nemo.handler({"input": job_input})
    assert out["transcribed"] is False and out["reason"] == reason
    assert set(out) == FAILURE_KEYS and out["image_tag"] == "nemo-v0.1.0"
    assert env.downloads == [] and env.fake.restores == []


def test_options_within_bounds_are_accepted():
    _, lang, engine, opts = handler_nemo.validate_transcribe_input(
        {"mode": "transcribe", "audio_url": "http://x.test/a", "language": "ES",
         "engine": "parakeet-tdt-0.6b-v3", "options": {"attention": "full", "att_context": 1024}})
    assert (lang, engine, opts) == ("es", "parakeet-tdt-0.6b-v3", {"attention": "full", "att_context": 1024})
    _, _, _, opts = handler_nemo.validate_transcribe_input(
        {"mode": "transcribe", "audio_url": "https://x.test/a", "language": "en",
         "engine": "canary-1b-v2", "options": {"beam_size": 5}})
    assert opts == {"beam_size": 5}


def test_parakeet_result_has_exactly_the_v021_keys_and_real_words(env):
    out = handler_nemo.handler(_job())
    assert out["transcribed"] is True and out["reason"] is None
    assert set(out) == V021_KEYS | {"detected_language"}
    assert out["detected_language"] is None and out["settings"]["language_source"] == "job"
    assert out["engine"] == out["model"] == "parakeet-tdt-0.6b-v3"
    assert out["engine_id"] == "parakeet-tdt-0.6b-v3@541d1f99c6@nemo-v0.1.0"
    words = FIXTURE["full"]["timestamp"]["word"]
    assert out["word_count"] == len(out["words"]) == len(words) == 22
    assert out["segment_count"] == len(out["segments"]) == 1
    assert [w["w"] for w in out["words"]] == [w["word"] for w in words]
    assert out["words"][1] == {"w": "so,", "start": 0.56, "end": 0.88, "score": None}
    assert out["segments"][0] == {"start": 0.24, "end": 10.56, "text": FIXTURE["full"]["text"]}
    assert out["scored_count"] == 0 and out["words_synthesised"] == 0 and out["align_ms"] == 0
    assert out["audio_secs"] == 11.0 and out["versions"]["cuda"] is None
    call = env.fake.models["parakeet-tdt-0.6b-v3"].transcribe_calls[0]
    assert call["timestamps"] is True and call["batch_size"] == 1 and call["verbose"] is False
    assert env.downloads == [URL] and len(env.made) == 1 and not os.path.exists(env.made[0])


def test_models_restore_from_the_build_time_extracted_directory(env):
    handler_nemo.handler(_job())
    handler_nemo.handler(_job("canary-1b-v2"))
    handler_nemo.handler(_job())
    root = handler_nemo.MODEL_DIR
    assert [(r["path"], r["extracted"]) for r in env.fake.restores] == [
        (os.path.join(root, "parakeet-tdt-0.6b-v3"),) * 2, (os.path.join(root, "canary-1b-v2"),) * 2]
    assert all(r["map_location"] == "cpu" for r in env.fake.restores)


def test_parakeet_local_attention_is_applied_once_per_process(env):
    first = handler_nemo.handler(_job())
    second = handler_nemo.handler(_job())
    model = env.fake.models["parakeet-tdt-0.6b-v3"]
    assert model.attention_calls == [("rel_pos_local_attn", [256, 256])]
    for out, changed in ((first, True), (second, False)):
        st = out["settings"]
        assert st["attention"] == "local" and st["att_context"] == 256
        assert st["self_attention_model"] == "rel_pos_local_attn" and st["att_context_size"] == [256, 256]
        assert st["attention_changed_this_job"] is changed


def test_parakeet_switches_attention_only_when_a_job_asks_for_another(env):
    handler_nemo.handler(_job(options={"att_context": 128}))
    full = handler_nemo.handler(_job(options={"attention": "full"}))
    handler_nemo.handler(_job(options={"attention": "full", "att_context": 512}))  # context unused when full
    handler_nemo.handler(_job())
    assert env.fake.models["parakeet-tdt-0.6b-v3"].attention_calls == [
        ("rel_pos_local_attn", [128, 128]), ("rel_pos", [-1, -1]), ("rel_pos_local_attn", [256, 256])]
    st = full["settings"]
    assert st["attention"] == "full" and st["att_context"] is None
    assert st["self_attention_model"] == "rel_pos" and st["att_context_size"] == [-1, -1]


@pytest.mark.parametrize("language", ["en", "es"])
def test_canary_transcribes_never_translates(env, language):
    out = handler_nemo.handler(_job("canary-1b-v2", language=language))
    assert out["transcribed"] is True and out["language"] == language and out["detected_language"] is None
    call = env.fake.models["canary-1b-v2"].transcribe_calls[0]
    assert call["source_lang"] == call["target_lang"] == language
    assert set(call) == {"audio", "batch_size", "timestamps", "verbose", "source_lang", "target_lang"}
    st = out["settings"]
    assert st["source_lang"] == st["target_lang"] == language and st["language_source"] == "job"
    assert st["timestamp_model_present"] is True and st["long_form_chunking"] is True
    assert out["engine_id"] == "canary-1b-v2@d455706339@nemo-v0.1.0"


def test_canary_records_a_missing_timestamp_model(env):
    env.fake.timestamp_model = False
    out = handler_nemo.handler(_job("canary-1b-v2"))
    st = out["settings"]
    assert st["timestamp_model_present"] is False and st["long_form_chunking"] is False
    assert st["word_timing"] == "decoder timestamp tokens"


def test_canary_beam_size_changes_decoding_only_when_it_differs(env):
    handler_nemo.handler(_job("canary-1b-v2"))
    handler_nemo.handler(_job("canary-1b-v2", options={"beam_size": 4}))
    out = handler_nemo.handler(_job("canary-1b-v2", options={"beam_size": 4}))
    assert env.fake.models["canary-1b-v2"].decoding_calls == [4]
    assert out["settings"]["beam_size"] == 4


@pytest.mark.parametrize("mode", ["no_words", "no_segments", "no_segment_key", "no_timestamp", "empty"])
def test_no_word_timings_is_a_failure_not_an_empty_transcript(env, mode):
    env.fake.mode = mode
    out = handler_nemo.handler(_job("canary-1b-v2"))
    assert out["transcribed"] is False and out["reason"] == "timestamps"
    assert out["words"] == [] and set(out) == FAILURE_KEYS and out["model"] == "canary-1b-v2"
    assert len(env.made) == 1 and not os.path.exists(env.made[0])


def test_engine_error_is_caught_and_the_temp_dir_removed(env):
    env.fake.mode = "raise"
    out = handler_nemo.handler(_job())
    assert out["transcribed"] is False and out["reason"] == "error" and out["engine"] == "parakeet-tdt-0.6b-v3"
    assert len(env.made) == 1 and not os.path.exists(env.made[0])
    assert any("reason=error type=RuntimeError" in m for m in env.log.messages)


def test_no_text_or_url_reaches_any_log(env):
    for job in (_job(), _job("canary-1b-v2", language="es")):
        assert handler_nemo.handler(job)["transcribed"] is True
    env.fake.mode = "raise"
    handler_nemo.handler(_job())
    joined = "\n".join(env.log.messages)
    assert "transcribed engine=parakeet-tdt-0.6b-v3" in joined  # the handler did log
    assert "a warning with no text" in joined  # NeMo's WARNING still gets through
    lowered = joined.lower()
    leaked = [t for t in TOKENS if len(t) > 3 and t.lower() in lowered]
    assert leaked == [] and "SECRET-TOKEN" not in joined and "example.test" not in joined
    assert logging.getLogger("nemo_logger").level == logging.WARNING
    assert env.fake.nemo_levels and set(env.fake.nemo_levels) == {logging.WARNING}
    for name in handler_nemo.QUIET_LOGGERS + ("urllib3",):
        assert logging.getLogger(name).level == logging.WARNING


def test_download_failure_reason(env, monkeypatch):
    def boom(url, dest):
        raise handler_nemo.TranscribeError("download")

    monkeypatch.setattr(handler_nemo, "_download", boom)
    out = handler_nemo.handler(_job())
    assert out["reason"] == "download" and env.fake.restores == []


def test_zero_length_audio_is_refused(env, monkeypatch):
    monkeypatch.setattr(handler_nemo, "_decode", lambda src, dest: 0.0)
    assert handler_nemo.handler(_job())["reason"] == "audio"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed here (the image has it)")
def test_real_ffmpeg_decode(tmp_path):
    out = tmp_path / "a.wav"
    secs = handler_nemo._decode(SAMPLE, str(out))
    assert 10.9 < secs < 11.1
    import wave
    with wave.open(str(out)) as w:
        assert (w.getnchannels(), w.getframerate(), w.getsampwidth()) == (1, 16000, 2)
    bad = tmp_path / "bad.mp3"
    bad.write_bytes(b"not audio at all")
    with pytest.raises(handler_nemo.TranscribeError) as exc:
        handler_nemo._decode(str(bad), str(tmp_path / "b.wav"))
    assert exc.value.reason == "audio"


def test_dockerfile_keeps_the_image_offline_and_inert():
    with open(os.path.join(ROOT, "Dockerfile.nemo")) as fh:
        text = fh.read()
    assert "WANDB_MODE=disabled" in text
    assert "HF_HUB_OFFLINE=1" in text and "TRANSFORMERS_OFFLINE=1" in text
    # Offline is set AFTER the bake, so the bake can download and the runtime cannot.
    assert text.index("download_models_nemo.py\n") < text.index("HF_HUB_OFFLINE=1")
    assert "runpod/base:1.4.0-cuda1281-ubuntu2204@sha256:6a1a66d92c5a" in text
    assert "python3.12 -m venv" in text and "--no-deps -r /app/requirements-nemo.txt && pip check" in text
    assert "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD" not in text and "weights_only" not in text
    assert 'CMD ["python", "-u", "/app/handler_nemo.py"]' in text


def test_live_image_files_are_untouched_by_the_nemo_image():
    with open(os.path.join(ROOT, "Dockerfile")) as fh:
        live = fh.read()
    assert "nemo" not in live.lower() and "python3.11 -m venv" in live


def test_lock_pins_nemo_torch_cu126_by_hash():
    with open(os.path.join(ROOT, "requirements-nemo.txt")) as fh:
        lines = [ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")]
    assert "nemo-toolkit==3.0.0" in lines and "runpod==1.12.0" in lines
    torch = [ln for ln in lines if ln.startswith("torch @ ")]
    assert len(torch) == 1 and "torch-2.12.0%2Bcu126-cp312" in torch[0] and "#sha256=" in torch[0]
    assert not any(ln.startswith("--") for ln in lines)  # no extra index: everything else is PyPI
    assert all("==" in ln or ln.startswith("torch @ ") for ln in lines)


def _fake_nemo_archive(path, members):
    with tarfile.open(path, "w") as tar:
        for name in members:
            data = name.encode()
            info = tarfile.TarInfo("./" + name)
            info.size = len(data)
            import io
            tar.addfile(info, io.BytesIO(data))


def test_bake_checks_size_hash_and_members_then_drops_the_archive(tmp_path):
    src = tmp_path / "src.nemo"
    _fake_nemo_archive(src, ("model_config.yaml", "model_weights.ckpt"))
    pin = {"repo": "r/m", "file": "m.nemo", "revision": "abc", "size": src.stat().st_size,
           "sha256": download_models_nemo._sha256(src), "members": ("model_config.yaml", "model_weights.ckpt")}
    calls = []

    def download(repo_id, filename, revision, local_dir):
        calls.append((repo_id, filename, revision))
        dest = os.path.join(local_dir, filename)
        shutil.copyfile(src, dest)
        return dest

    models = tmp_path / "models"
    models.mkdir()
    out = download_models_nemo.bake("eng", pin, model_dir=str(models), download=download)
    assert calls == [("r/m", "m.nemo", "abc")]
    assert sorted(os.listdir(out)) == ["model_config.yaml", "model_weights.ckpt"]
    assert os.listdir(models) == ["eng"]  # archive and temp dir gone

    for bad in ({"sha256": "0" * 64}, {"size": pin["size"] + 1},
                {"members": ("model_config.yaml", "timestamps_asr_model_weights.ckpt")}):
        with pytest.raises(AssertionError):
            download_models_nemo.bake("eng", {**pin, **bad}, model_dir=str(models), download=download)


def test_pins_match_the_verified_hub_files():
    p, c = handler_nemo.MODELS["parakeet-tdt-0.6b-v3"], handler_nemo.MODELS["canary-1b-v2"]
    assert p["revision"].startswith("541d1f99c6") and p["sha256"].startswith("3cbdc858") and p["size"] == 2509332480
    assert c["revision"].startswith("d455706339") and c["sha256"].startswith("ae5ef1bf") and c["size"] == 6358958080
    assert "timestamps_asr_model_weights.ckpt" in c["members"]


def test_bake_refuses_an_archive_member_outside_its_directory(tmp_path):
    """The tarfile "data" filter: a member path escaping the model dir is refused, not
    written (Python 3.12's default would extract it with only a DeprecationWarning)."""
    import io
    src = tmp_path / "evil.nemo"
    with tarfile.open(src, "w") as tar:
        for name in ("./model_config.yaml", "./model_weights.ckpt", "../escaped.txt"):
            info = tarfile.TarInfo(name)
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
    pin = {"repo": "r/m", "file": "m.nemo", "revision": "abc", "size": src.stat().st_size,
           "sha256": download_models_nemo._sha256(src), "members": ("model_config.yaml", "model_weights.ckpt")}

    def download(repo_id, filename, revision, local_dir):
        dest = os.path.join(local_dir, filename)
        shutil.copyfile(src, dest)
        return dest

    models = tmp_path / "models"
    models.mkdir()
    with pytest.raises(tarfile.FilterError):
        download_models_nemo.bake("eng", pin, model_dir=str(models), download=download)
    assert not (models / "escaped.txt").exists() and not (tmp_path / "escaped.txt").exists()
