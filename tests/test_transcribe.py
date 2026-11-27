"""Transcribe-mode shape tests. WhisperX, faster-whisper, torch and the network are
faked; the real engines are exercised on samples/jfk.wav as described in the
README ("Local checks")."""

import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import handler  # noqa: E402

SR = 16000
SAMPLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "samples", "jfk.wav")


class FakeAudio:
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n


class FakePipeline:
    def __init__(self, fake):
        self.fake = fake

    def transcribe(self, audio, batch_size=None, language=None, chunk_size=30):
        self.fake.transcribe_calls.append({"batch_size": batch_size, "language": language,
                                           "chunk_size": chunk_size})
        if self.fake.mode == "raise":
            raise RuntimeError("cuda exploded")
        return {"segments": [{"start": 0.0, "end": 4.0, "text": " And so my fellow Americans,"},
                             {"start": 5.0, "end": 9.0, "text": " ask not what your country"}],
                "language": language}


class FakeWhisperX(types.ModuleType):
    def __init__(self):
        super().__init__("whisperx")
        self.mode = "ok"
        self.load_model_calls = []
        self.transcribe_calls = []
        self.align_calls = []

    def load_audio(self, path):
        assert os.path.exists(path)
        return FakeAudio(SR * 11)

    def load_model(self, arch, device, **kw):
        self.load_model_calls.append({"arch": arch, "device": device, **kw})
        return FakePipeline(self)

    def align(self, segments, model, metadata, audio, device, return_char_alignments=False):
        self.align_calls.append({"model": model, "language": metadata["language"]})
        out = []
        for k, seg in enumerate(segments):
            tokens = seg["text"].split()
            if self.mode == "unaligned" and k == 1:
                out.append({"start": seg["start"], "end": seg["end"], "text": seg["text"], "words": []})
                continue
            words = [{"word": t, "start": seg["start"] + i * 0.5, "end": seg["start"] + i * 0.5 + 0.4,
                      "score": 0.875} for i, t in enumerate(tokens)]
            if self.mode == "partial" and k == 1:
                # whisperx's real partial case: a token with no character in the
                # aligner's dictionary ("1961", a symbol) comes back untimed beside
                # timed neighbours.
                for i in (1, 3):
                    words[i] = {"word": tokens[i], "start": None, "end": None, "score": None}
            out.append({"start": seg["start"], "end": seg["end"], "text": seg["text"], "words": words})
        return {"segments": out, "word_segments": [w for s in out for w in s["words"]]}


class FakeWord:
    def __init__(self, word, start, end, probability):
        self.word, self.start, self.end, self.probability = word, start, end, probability


class FakeSeg:
    def __init__(self, start, end, text, words):
        self.start, self.end, self.text, self.words = start, end, text, words


class FakeWhisperModel:
    def __init__(self):
        self.calls = []

    def transcribe(self, audio, **kw):
        self.calls.append(kw)

        def gen():
            yield FakeSeg(0.0, 2.1, " And so, my fellow",
                          [FakeWord(" And", 0.0, 0.3, 0.91), FakeWord(" so,", 0.3, 0.6, 0.88),
                           FakeWord(" my", 0.7, 0.9, 0.97), FakeWord(" fellow", 0.9, 1.4, 0.95)])
            yield FakeSeg(2.2, 2.3, "  ", [])
            yield FakeSeg(3.0, 4.0, " Americans.", [FakeWord(" Americans.", 3.0, 3.9, 0.99)])

        return gen(), types.SimpleNamespace(language=kw.get("language"))


@pytest.fixture
def env(monkeypatch, tmp_path):
    fake = FakeWhisperX()
    monkeypatch.setitem(sys.modules, "whisperx", fake)
    whisper = FakeWhisperModel()
    whisper_models = []

    def fake_get_whisper(model=handler.WHISPER_MODEL):
        whisper_models.append(model)
        return (whisper, "cpu", "int8")

    monkeypatch.setattr(handler, "_get_whisper", fake_get_whisper)
    loaded = []

    def fake_get_model(language="en"):
        loaded.append(language)
        return (f"align-{language}", {"language": language}, "cpu")

    monkeypatch.setattr(handler, "_get_model", fake_get_model)
    downloads = []

    def fake_download(url, dest):
        downloads.append(url)
        with open(SAMPLE, "rb") as src, open(dest, "wb") as fh:
            data = src.read()
            fh.write(data)
        return len(data)

    monkeypatch.setattr(handler, "_download", fake_download)
    made = []
    real_mkdtemp = handler.tempfile.mkdtemp

    def mkdtemp(**kw):
        d = real_mkdtemp(dir=tmp_path, **kw)
        made.append(d)
        return d

    monkeypatch.setattr(handler.tempfile, "mkdtemp", mkdtemp)
    return types.SimpleNamespace(fake=fake, whisper=whisper, made=made, loaded=loaded, downloads=downloads,
                                 whisper_models=whisper_models)


def _job(engine, **extra):
    job_input = {"mode": "transcribe", "engine": engine, "language": "en",
                 "audio_url": "https://example.test/samples/jfk.wav"}
    job_input.update(extra)
    return {"id": "t", "input": job_input}


def test_sample_is_present():
    with open(SAMPLE, "rb") as fh:
        assert fh.read(4) == b"RIFF"


def test_whisperx_engine_is_batched_then_aligned(env):
    out = handler.handler(_job("whisperx"))
    assert out["transcribed"] is True and out["reason"] is None
    assert out["engine"] == "whisperx" and out["engine_id"] == f"whisperx/large-v3@{handler.IMAGE_TAG}"
    assert out["language"] == "en" and out["model"] == "large-v3"
    assert [s["text"] for s in out["segments"]] == ["And so my fellow Americans,", "ask not what your country"]
    assert all(set(w) == {"w", "start", "end", "score"} for w in out["words"])
    assert [w["w"] for w in out["words"]][:3] == ["And", "so", "my"]
    assert out["word_count"] == 10 == out["scored_count"] and out["words_synthesised"] == 0
    assert out["vad_chunks"] == 2 and out["audio_secs"] == 11.0
    # The library defaults reached whisperx, and the settings report says so.
    lm = env.fake.load_model_calls[0]
    assert lm["arch"] == "large-v3" and lm["language"] == "en" and lm["vad_method"] == "pyannote"
    assert lm["vad_options"] == {"chunk_size": 30, "vad_onset": 0.5, "vad_offset": 0.363}
    assert lm["model"] is env.whisper
    assert env.fake.transcribe_calls == [{"batch_size": 16, "language": "en", "chunk_size": 30}]
    assert env.fake.align_calls == [{"model": "align-en", "language": "en"}]
    st = out["settings"]
    assert st["path"] == "batched" and st["chunk_size"] == 30 and st["batch_size"] == 16
    assert st["align_model"] == "WAV2VEC2_ASR_BASE_960H"
    assert env.whisper.calls == []  # the sequential path never ran
    assert len(env.made) == 1 and not os.path.exists(env.made[0])


def test_whisperx_options_override_within_bounds(env):
    out = handler.handler(_job("whisperx", options={"chunk_size": 10, "vad_onset": 0.3, "batch_size": 4}))
    assert out["transcribed"] is True
    assert env.fake.load_model_calls[0]["vad_options"] == {"chunk_size": 10, "vad_onset": 0.3, "vad_offset": 0.363}
    assert env.fake.transcribe_calls[0]["chunk_size"] == 10 and env.fake.transcribe_calls[0]["batch_size"] == 4
    assert out["settings"]["chunk_size"] == 10 and out["settings"]["vad_onset"] == 0.3


def test_whisperx_unaligned_segment_keeps_its_words(env):
    env.fake.mode = "unaligned"
    out = handler.handler(_job("whisperx"))
    assert out["word_count"] == 10 and out["words_synthesised"] == 5 and out["scored_count"] == 5
    tail = out["words"][5:]
    assert [w["w"] for w in tail] == ["ask", "not", "what", "your", "country"]
    assert all(w["score"] is None for w in tail)
    assert tail[0]["start"] == 5.0 and tail[-1]["end"] == 9.0
    assert [s["text"] for s in out["segments"]][1] == "ask not what your country"


def test_whisperx_partly_untimed_segment_loses_no_word(env):
    """3 of 5 words timed in segment 2: all 5 survive, in order, and the whole
    segment is spread evenly with score None (the WHC behaviour, see README)."""
    env.fake.mode = "partial"
    out = handler.handler(_job("whisperx"))
    assert [w["w"] for w in out["words"]] == "And so my fellow Americans, ask not what your country".split()
    assert out["word_count"] == 10 and out["words_synthesised"] == 5 and out["scored_count"] == 5
    tail = out["words"][5:]
    assert all(w["score"] is None for w in tail)
    assert [w["start"] for w in tail] == [5.0, 5.8, 6.6, 7.4, 8.2] and tail[-1]["end"] == 9.0
    assert all(w["score"] == 0.875 for w in out["words"][:5])


def test_faster_whisper_engine_is_sequential_with_vad(env):
    out = handler.handler(_job("faster-whisper", language="es"))
    assert out["transcribed"] is True and out["engine"] == "faster-whisper"
    assert out["engine_id"] == f"faster-whisper/large-v3@{handler.IMAGE_TAG}"
    # No options: the library defaults, passed explicitly (v0.2.0 behaviour).
    assert env.whisper.calls == [{"language": "es", "beam_size": 5, "word_timestamps": True, "vad_filter": True,
                                  "condition_on_previous_text": True, "hallucination_silence_threshold": None,
                                  "compression_ratio_threshold": 2.4}]
    assert env.fake.load_model_calls == [] and env.fake.align_calls == [] and env.loaded == []
    assert [s["text"] for s in out["segments"]] == ["And so, my fellow", "Americans."]  # blank segment dropped
    assert out["words"][1] == {"w": "so,", "start": 0.3, "end": 0.6, "score": 0.88}
    assert out["word_count"] == 5 == out["scored_count"]
    assert out["settings"]["path"] == "sequential" and out["settings"]["vad_filter"] is True
    assert out["settings"]["vad"]["min_silence_duration_ms"] == 2000
    assert out["settings"]["condition_on_previous_text"] is True
    assert out["settings"]["hallucination_silence_threshold"] is None
    assert out["settings"]["compression_ratio_threshold"] == 2.4


def test_faster_whisper_options_override_within_bounds(env):
    out = handler.handler(_job("faster-whisper", options={"condition_on_previous_text": False,
                                                          "hallucination_silence_threshold": 2,
                                                          "compression_ratio_threshold": 1.8}))
    assert out["transcribed"] is True
    call = env.whisper.calls[0]
    assert call["condition_on_previous_text"] is False
    assert call["hallucination_silence_threshold"] == 2.0 and isinstance(call["hallucination_silence_threshold"], float)
    assert call["compression_ratio_threshold"] == 1.8
    st = out["settings"]
    assert st["condition_on_previous_text"] is False and st["hallucination_silence_threshold"] == 2.0
    assert st["compression_ratio_threshold"] == 1.8 and st["path"] == "sequential"
    # An explicit null keeps the threshold off.
    handler.handler(_job("faster-whisper", options={"hallucination_silence_threshold": None}))
    assert env.whisper.calls[1]["hallucination_silence_threshold"] is None


def test_spanish_whisperx_aligns_with_spanish_model(env):
    out = handler.handler(_job("whisperx", language="es"))
    assert out["language"] == "es" and out["settings"]["align_model"] == "VOXPOPULI_ASR_BASE_10K_ES"
    assert env.fake.align_calls == [{"model": "align-es", "language": "es"}]
    assert env.fake.load_model_calls[0]["language"] == "es"


@pytest.mark.parametrize("extra,reason", [
    ({"audio_url": "ftp://x"}, "input"),
    ({"audio_url": None}, "input"),
    ({"language": None}, "input"),
    ({"language": "fr"}, "language"),
    ({"engine": "parakeet"}, "engine"),
    ({"engine": None}, "engine"),
    ({"options": "wide"}, "input"),
    ({"options": {"chunk_size": 60}}, "options"),
    ({"options": {"chunk_size": 12.5}}, "options"),
    ({"options": {"batch_size": True}}, "options"),
    ({"options": {"vad_onset": float("nan")}}, "options"),
    ({"options": {"beam_size": 1}}, "options"),
    ({"engine": "faster-whisper", "options": {"chunk_size": 10}}, "options"),
    ({"engine": "whisperx", "options": {"condition_on_previous_text": False}}, "options"),
    ({"engine": "faster-whisper", "options": {"condition_on_previous_text": 0}}, "options"),
    ({"engine": "faster-whisper", "options": {"condition_on_previous_text": "false"}}, "options"),
    ({"engine": "faster-whisper", "options": {"hallucination_silence_threshold": 0.1}}, "options"),
    ({"engine": "faster-whisper", "options": {"hallucination_silence_threshold": 30}}, "options"),
    ({"engine": "faster-whisper", "options": {"hallucination_silence_threshold": True}}, "options"),
    ({"engine": "faster-whisper", "options": {"compression_ratio_threshold": 0.4}}, "options"),
    ({"engine": "faster-whisper", "options": {"compression_ratio_threshold": 5.5}}, "options"),
    ({"engine": "faster-whisper", "options": {"compression_ratio_threshold": float("inf")}}, "options"),
    ({"engine": "faster-whisper", "options": {"compression_ratio_threshold": None}}, "options"),
])
def test_bad_transcribe_input(env, extra, reason):
    out = handler.handler(_job(**{"engine": "whisperx", **extra}))
    assert out["transcribed"] is False and out["reason"] == reason
    assert out["words"] == [] and out["segments"] == []
    assert env.made == [] and env.downloads == []


def test_download_failure_and_temp_dir_removed(env, monkeypatch):
    def boom(url, dest):
        raise handler.AlignError("download")

    monkeypatch.setattr(handler, "_download", boom)
    out = handler.handler(_job("faster-whisper"))
    assert out["transcribed"] is False and out["reason"] == "download" and out["engine"] == "faster-whisper"
    assert len(env.made) == 1 and not os.path.exists(env.made[0])


def test_engine_crash_is_a_failure_not_a_raise(env):
    env.fake.mode = "raise"
    out = handler.handler(_job("whisperx"))
    assert out["transcribed"] is False and out["reason"] == "error"
    assert len(env.made) == 1 and not os.path.exists(env.made[0])


def test_logs_carry_no_text_or_url(env, caplog):
    handler.log.propagate = True
    try:
        with caplog.at_level("INFO", logger="aligner"):
            handler.handler(_job("whisperx"))
            handler.handler(_job("faster-whisper"))
    finally:
        handler.log.propagate = False
    text = caplog.text
    assert "Americans" not in text and "fellow" not in text and "example.test" not in text
    assert "transcribed engine=whisperx language=en" in text
    assert "transcribed engine=faster-whisper language=en" in text


def test_one_whisperx_subclass_model_serves_both_engines(monkeypatch):
    """The batched pipeline needs generate_segment_batched, which only
    whisperx.asr.WhisperModel has; a plain faster_whisper.WhisperModel broke the
    first real run with AttributeError."""
    made = []

    class SubclassModel:
        def __init__(self, path, device, compute_type):
            made.append((path, device, compute_type))

    asr = types.ModuleType("whisperx.asr")
    asr.WhisperModel = SubclassModel
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "whisperx", types.ModuleType("whisperx"))
    monkeypatch.setitem(sys.modules, "whisperx.asr", asr)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "faster_whisper", None)  # importing it would fail the test
    monkeypatch.setattr(handler, "_WHISPERS", {})
    first = handler._get_whisper()
    assert isinstance(first[0], SubclassModel) and first[1:] == ("cpu", "int8")
    assert handler._get_whisper() is first and made == [(handler.WHISPER_DIR, "cpu", "int8")]
    # v0.2.2: large-v2 is a second instance from its own directory, loaded on first ask.
    v2 = handler._get_whisper("large-v2")
    assert v2 is not first and handler._get_whisper("large-v2") is v2 and handler._get_whisper() is first
    assert made == [(handler.WHISPER_DIR, "cpu", "int8"), (handler.WHISPER_DIR_V2, "cpu", "int8")]
    assert handler.WHISPER_DIR.endswith("faster-whisper-large-v3")
    assert handler.WHISPER_DIR_V2.endswith("faster-whisper-large-v2")


# ── v0.2.2: the `model` option (the large-v2 checkpoint probe) ─────────────

@pytest.mark.parametrize("engine", ["whisperx", "faster-whisper"])
def test_default_job_loads_large_v3_only_and_says_so(env, engine):
    out = handler.handler(_job(engine))
    assert env.whisper_models == ["large-v3"]
    assert out["model"] == "large-v3" and out["engine_id"] == f"{engine}/large-v3@{handler.IMAGE_TAG}"
    assert out["settings"]["model"] == "large-v3"


@pytest.mark.parametrize("engine", ["whisperx", "faster-whisper"])
def test_a_large_v2_job_loads_v2_and_every_field_says_so(env, engine):
    out = handler.handler(_job(engine, options={"model": "large-v2"}))
    assert out["transcribed"] is True
    assert env.whisper_models == ["large-v2"]
    assert out["model"] == "large-v2" and out["engine_id"] == f"{engine}/large-v2@{handler.IMAGE_TAG}"
    assert out["settings"]["model"] == "large-v2"


def test_the_model_option_changes_only_the_weights(env):
    """Same decoding call with v2 as with v3: only the checkpoint differs."""
    handler.handler(_job("faster-whisper", options={"condition_on_previous_text": False}))
    handler.handler(_job("faster-whisper", options={"condition_on_previous_text": False, "model": "large-v2"}))
    assert env.whisper.calls[0] == env.whisper.calls[1]
    handler.handler(_job("whisperx", options={"vad_onset": 0.3, "vad_offset": 0.2}))
    handler.handler(_job("whisperx", options={"vad_onset": 0.3, "vad_offset": 0.2, "model": "large-v2"}))
    a, b = env.fake.load_model_calls
    assert a["arch"] == "large-v3" and b["arch"] == "large-v2"
    assert {k: v for k, v in a.items() if k != "arch"} == {k: v for k, v in b.items() if k != "arch"}
    assert env.fake.transcribe_calls[0] == env.fake.transcribe_calls[1]
    assert env.whisper_models == ["large-v3", "large-v2", "large-v3", "large-v2"]


def test_a_default_job_is_unchanged_from_v021_apart_from_the_model_echo(env):
    out = handler.handler(_job("faster-whisper"))
    assert env.whisper.calls == [{"language": "en", "beam_size": 5, "word_timestamps": True, "vad_filter": True,
                                  "condition_on_previous_text": True, "hallucination_silence_threshold": None,
                                  "compression_ratio_threshold": 2.4}]
    assert out["model"] == handler.WHISPER_MODEL == "large-v3"


@pytest.mark.parametrize("engine", ["whisperx", "faster-whisper"])
@pytest.mark.parametrize("value", ["large-v1", "large", "LARGE-V2", "large-v3-turbo", "", None, 2, True, ["large-v2"]])
def test_any_other_model_value_is_refused(env, engine, value):
    out = handler.handler(_job(engine, options={"model": value}))
    assert out["transcribed"] is False and out["reason"] == "options"
    assert env.whisper_models == [] and env.made == []


def test_align_mode_ignores_the_model_option_and_never_loads_whisper(monkeypatch):
    def boom(model="large-v3"):
        raise AssertionError("alignment must not load a transcription model")

    monkeypatch.setattr(handler, "_get_whisper", boom)
    assert handler.validate_input  # align mode's validator is unchanged and has no model option
    assert "model" not in handler.validate_input.__code__.co_varnames


# ── v0.2.3: the openai-whisper (reference decoder) engine ──────────────────

OW_ALIGNMENT_TABLE = {"large-v2": b"ABzY8zd-fake-large-v2-heads"}


class FakeOpenAIWhisperModel:
    def __init__(self, path, device):
        self.path, self.device = path, device
        self.heads, self.calls = [], []
        self.mode = "ok"

    def set_alignment_heads(self, dump):
        self.heads.append(dump)

    def transcribe(self, audio, **kw):
        self.calls.append(kw)
        if self.mode == "raise":
            raise RuntimeError("CUDA out of memory")
        return {"text": " And so, my fellow Americans.", "language": kw.get("language"), "segments": [
            {"id": 0, "start": 0.0, "end": 2.2, "text": " And so, my fellow", "temperature": 0.0,
             "avg_logprob": -0.21, "compression_ratio": 1.1, "no_speech_prob": 0.01,
             "words": [{"word": " And", "start": 0.0, "end": 0.3, "probability": 0.91},
                       {"word": " so,", "start": 0.3, "end": 0.6, "probability": 0.8812},
                       {"word": " my", "start": 0.7, "end": 0.9, "probability": 0.97},
                       {"word": " fellow", "start": 0.9, "end": 1.4, "probability": 0.95}]},
            {"id": 1, "start": 2.2, "end": 2.3, "text": "  ", "temperature": 0.4, "avg_logprob": -1.2,
             "compression_ratio": 2.6, "no_speech_prob": 0.7, "words": []},
            {"id": 2, "start": 3.0, "end": 4.0, "text": " Americans.", "temperature": 0.2,
             "avg_logprob": -0.4, "compression_ratio": 0.9, "no_speech_prob": 0.02,
             "words": [{"word": " Americans.", "start": 3.0, "end": 3.9, "probability": 0.99}]}]}


def _fake_whisper_module(made):
    """Exactly what handler imports from openai-whisper: load_model, _ALIGNMENT_HEADS and
    transcribe (whose SIGNATURE defaults the handler echoes; these are 20250625's)."""
    mod = types.ModuleType("whisper")

    def load_model(name, device=None, download_root=None, in_memory=False):
        model = FakeOpenAIWhisperModel(name, device)
        made.append(model)
        return model

    def transcribe(model, audio, *, verbose=None, temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                   compression_ratio_threshold=2.4, logprob_threshold=-1.0, no_speech_threshold=0.6,
                   condition_on_previous_text=True, initial_prompt=None, carry_initial_prompt=False,
                   word_timestamps=False, prepend_punctuations="", append_punctuations="",
                   clip_timestamps="0", hallucination_silence_threshold=None, **decode_options):
        raise AssertionError("the handler calls model.transcribe, not this")

    mod.load_model, mod.transcribe, mod._ALIGNMENT_HEADS = load_model, transcribe, OW_ALIGNMENT_TABLE
    return mod


@pytest.fixture
def ow(env, monkeypatch):
    made = []
    monkeypatch.setitem(sys.modules, "whisper", _fake_whisper_module(made))
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(handler, "_OPENAI_WHISPER", None)
    env.ow_made = made
    return env


def test_openai_whisper_defaults_are_the_package_api_defaults(ow):
    out = handler.handler(_job("openai-whisper"))
    assert out["transcribed"] is True and out["engine"] == "openai-whisper"
    assert out["engine_id"] == f"openai-whisper/large-v2@{handler.IMAGE_TAG}" and out["model"] == "large-v2"
    model = ow.ow_made[0]
    # Greedy (no beam_size / best_of passed), word timestamps on, silent, the job's language.
    assert model.calls == [{"language": "en", "task": "transcribe", "word_timestamps": True,
                            "condition_on_previous_text": True, "verbose": None}]
    st = out["settings"]
    assert st["path"] == "reference" and st["vad"] == "none"
    assert st["beam_size"] is None and st["best_of"] is None and st["condition_on_previous_text"] is True
    assert st["temperature"] == [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    assert st["compression_ratio_threshold"] == 2.4 and st["logprob_threshold"] == -1.0
    assert st["no_speech_threshold"] == 0.6 and st["hallucination_silence_threshold"] is None
    assert st["fp16"] is False and st["device"] == "cpu" and st["word_timestamps"] is True
    assert st["alignment_heads"] == "large-v2 (set explicitly)"
    # Pipeline-difference evidence: segments 1 and 2 fell back (temperature > 0).
    assert st["fallback_segments"] == 2 and st["compression_ratio_max"] == 2.6 and st["avg_logprob_min"] == -1.2
    assert out["versions"].keys() == {"openai-whisper", "torch", "numba"}


def test_openai_whisper_cli_profile_and_nocond_are_passed_through(ow):
    handler.handler(_job("openai-whisper", options={"beam_size": 5, "best_of": 5}))
    handler.handler(_job("openai-whisper", options={"condition_on_previous_text": False}))
    a, b = ow.ow_made[0].calls
    assert a["beam_size"] == 5 and a["best_of"] == 5 and a["condition_on_previous_text"] is True
    assert "beam_size" not in b and "best_of" not in b and b["condition_on_previous_text"] is False


def test_openai_whisper_loads_once_by_path_with_large_v2_alignment_heads(ow):
    handler.handler(_job("openai-whisper"))
    handler.handler(_job("openai-whisper", options={"beam_size": 2}))
    assert len(ow.ow_made) == 1
    model = ow.ow_made[0]
    assert model.path == handler.OPENAI_WHISPER_PATH and model.path.endswith("openai-whisper/large-v2.pt")
    assert model.heads == [OW_ALIGNMENT_TABLE["large-v2"]]  # exactly the package's large-v2 table, once
    assert ow.whisper_models == []  # the faster-whisper models are never touched


def test_openai_whisper_output_has_exactly_the_other_engines_keys(ow):
    ref = handler.handler(_job("faster-whisper"))
    out = handler.handler(_job("openai-whisper"))
    assert set(out) == set(ref) == {
        "transcribed", "reason", "engine", "engine_id", "model", "language", "segments", "words", "settings",
        "versions", "image_tag", "exec_ms", "download_ms", "segment_count", "word_count", "scored_count",
        "audio_secs", "words_synthesised", "transcribe_ms", "align_ms"}
    assert [s["text"] for s in out["segments"]] == ["And so, my fellow", "Americans."]  # blank dropped
    assert out["words"][1] == {"w": "so,", "start": 0.3, "end": 0.6, "score": 0.881}
    assert out["word_count"] == 5 == out["scored_count"] and out["words_synthesised"] == 0 and out["align_ms"] == 0


@pytest.mark.parametrize("options", [
    {"model": "large-v3"}, {"model": "large"}, {"beam_size": 0}, {"beam_size": 6}, {"beam_size": True},
    {"beam_size": 2.5}, {"beam_size": "5"}, {"best_of": 6}, {"best_of": False},
    {"condition_on_previous_text": "false"}, {"condition_on_previous_text": 0}, {"temperature": 0},
    {"vad_onset": 0.3}, {"chunk_size": 10}, {"compression_ratio_threshold": 2.0},
])
def test_openai_whisper_refuses_anything_outside_its_four_options(ow, options):
    out = handler.handler(_job("openai-whisper", options=options))
    assert out["transcribed"] is False and out["reason"] == "options"
    assert ow.ow_made == [] and ow.made == []


def test_openai_whisper_accepts_explicit_nulls_and_bounds(ow):
    for options in ({"beam_size": None, "best_of": None}, {"beam_size": 1}, {"best_of": 5}, {"model": "large-v2"}):
        assert handler.handler(_job("openai-whisper", options=options))["transcribed"] is True


def test_openai_whisper_crash_is_a_failure_and_the_temp_dir_goes(ow):
    handler.handler(_job("openai-whisper"))
    ow.ow_made[0].mode = "raise"
    out = handler.handler(_job("openai-whisper"))
    assert out["transcribed"] is False and out["reason"] == "error" and out["engine"] == "openai-whisper"
    assert len(ow.made) == 2 and not any(os.path.exists(d) for d in ow.made)


def test_openai_whisper_logs_carry_no_text_or_url(ow, caplog):
    handler.log.propagate = True
    try:
        with caplog.at_level("INFO", logger="aligner"):
            handler.handler(_job("openai-whisper"))
    finally:
        handler.log.propagate = False
    assert "Americans" not in caplog.text and "fellow" not in caplog.text and "example.test" not in caplog.text
    assert "transcribed engine=openai-whisper language=en" in caplog.text


def test_the_other_engines_still_reject_openai_whisper_options(env):
    for engine in ("whisperx", "faster-whisper"):
        out = handler.handler(_job(engine, options={"beam_size": 5}))
        assert out["reason"] == "options"
