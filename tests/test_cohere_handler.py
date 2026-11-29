"""TRIAL Cohere Transcribe handler (handler_cohere.py) tests.

Pure parts run without a GPU, torch or transformers (both faked where the handler imports them).
Every model output used is REAL:
- tests/fixtures/cohere_jfk_generate.json: the model's own generate() token ids and decoded text for
  samples/jfk.wav, made in the built image (see its "source").
- tests/fixtures/cohere_generation_config.json / cohere_preprocessor_config.json: the hub files at the
  pinned revision, byte for byte.
The split-boundary test needs the real transformers feature extractor and runs inside the image
(README, "Trial Cohere Transcribe image"); it is skipped where transformers is not installed.
"""

import json
import logging
import os
import shutil
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import download_models_cohere  # noqa: E402
import handler_cohere as h  # noqa: E402

FIX = os.path.join(ROOT, "tests", "fixtures")
with open(os.path.join(FIX, "cohere_jfk_generate.json")) as _fh:
    JFK = json.load(_fh)
PLAIN = "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country."
URL = "https://example.test/sign/sermons/SECRET-TOKEN/jfk.wav"
JOB = {"audio_url": URL, "language": "en"}
RESULT_KEYS = {"transcribed", "reason", "engine", "engine_id", "image_tag", "language", "detected_language", "text",
               "chunks", "chunk_count", "truncated_chunks", "word_count", "audio_secs", "download_ms",
               "transcribe_ms", "exec_ms", "peak_gpu_mb", "gpu_name", "settings", "versions"}
FAILURE_KEYS = {"transcribed", "reason", "engine", "text", "chunks", "image_tag", "exec_ms"}


# ── fakes for torch, the model and the processor (outputs are the fixture's real ids) ──

class Seq(list):
    def __getitem__(self, k):
        r = list.__getitem__(self, k)
        return Seq(r) if isinstance(k, slice) else r

    def tolist(self):
        return list(self)


class T:  # a tensor stand-in: .shape and .to only
    def __init__(self, shape):
        self.shape = shape

    def to(self, *a, **k):
        return self


class FakeTokenizer:
    def decode(self, ids, skip_special_tokens=True):
        assert skip_special_tokens
        return JFK["decoded"] if list(ids) == JFK["sequence"][len(JFK["prompt_ids"]):] else "x"


class FakeProcessor:
    def __init__(self):
        self.tokenizer = FakeTokenizer()
        self.feature_extractor = types.SimpleNamespace(max_audio_clip_s=35.0, overlap_chunk_second=5.0,
                                                       sampling_rate=16000)
        self.calls = []

    def __call__(self, audio, language, sampling_rate, return_tensors):
        self.calls.append({"pieces": [len(a) for a in audio], "language": language, "sr": sampling_rate})
        n = len(audio)
        return {"input_features": T((n, 100, 128)), "attention_mask": T((n, 100)),
                "decoder_input_ids": T((n, len(JFK["prompt_ids"]))), "audio_chunk_index": [(i, None) for i in range(n)]}

    @staticmethod
    def _reassemble_chunk_texts(texts, index, sep):  # transformers 5.24.1 processing_cohere_asr.py:122-166
        parts = [t for t in texts if t and t.strip()]
        return [sep.join([parts[0].rstrip()] + [t.strip() for t in parts[1:]])] if parts else [""]


class FakeModel:
    def __init__(self, seq):
        self.seq = seq
        self.generation_config = types.SimpleNamespace(eos_token_id=JFK["eos_token_id"])
        self.dtype = "float32"
        self.calls = []

    def generate(self, **kw):
        self.calls.append(kw)
        return [Seq(self.seq) for _ in range(kw["input_features"].shape[0])]


class _NoGrad:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


FAKE_TORCH = types.SimpleNamespace(
    cuda=types.SimpleNamespace(is_available=lambda: False, reset_peak_memory_stats=lambda: None,
                               max_memory_allocated=lambda: 0, get_arch_list=lambda: [],
                               get_device_name=lambda i: "none"),
    inference_mode=_NoGrad, version=types.SimpleNamespace(cuda="12.8"),
    _C=types.SimpleNamespace(_cuda_getArchFlags=lambda: "sm_70 sm_75 sm_80 sm_86 sm_90 sm_100 sm_120"))


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "torch", FAKE_TORCH)
    monkeypatch.setattr(h, "_LOADED", {})
    calls = {"download": 0, "fetch": 0}

    def fake_download(url, dest):
        calls["download"] += 1
        open(dest, "wb").write(b"RIFF")
        return 4

    def fake_fetch(*a, **k):
        calls["fetch"] += 1
        raise AssertionError("fetch must not run in these tests")

    monkeypatch.setattr(h, "_download", fake_download)
    monkeypatch.setattr(download_models_cohere, "fetch", fake_fetch)
    monkeypatch.setattr(h, "_load_audio", lambda path: [0.0] * (11 * 16000))
    model, proc = FakeModel(JFK["sequence"]), FakeProcessor()
    loaded = {"model": model, "processor": proc, "device": "cpu", "dtype": "float32",
              "gen_kwargs": {"max_new_tokens": 256}, "gen_source": "model card (generation_config.json sets no length)",
              "fetch_ms": 0, "load_ms": 0}
    return types.SimpleNamespace(calls=calls, model=model, proc=proc, loaded=loaded, tmp=tmp_path)


def test_the_jfk_fixture_is_real_model_output():
    assert "cohere-trial-v0.1.0" in JFK["source"] and "d552dadc" in JFK["source"]
    assert JFK["decoded"] == JFK["handler_text"] == PLAIN
    assert JFK["sequence"][:len(JFK["prompt_ids"])] == JFK["prompt_ids"]
    assert JFK["sequence"][-1] == JFK["eos_token_id"] == 3
    assert JFK["gen_kwargs"] == {"max_new_tokens": 256}


@pytest.mark.parametrize("options", [{}, None, {"max_new_tokens": 512}, "x"])
def test_a_job_carrying_any_options_key_is_refused_before_any_work(env, options):
    out = h.handler({"input": {**JOB, "options": options}})
    assert out["transcribed"] is False and out["reason"] == "options"
    assert set(out) == FAILURE_KEYS and out["image_tag"] == "cohere-trial-v0.1.0"
    assert env.calls == {"download": 0, "fetch": 0} and h._LOADED == {}


@pytest.mark.parametrize("job_input, reason", [
    (None, "input"), ([], "input"),
    ({**JOB, "mode": "transcribe"}, "input"),            # bare input: no mode
    ({**JOB, "engine": "cohere-transcribe"}, "input"),   # no engine either
    ({"language": "en"}, "input"), ({**JOB, "audio_url": "ftp://x"}, "input"),
    ({**JOB, "language": 7}, "input"), ({**JOB, "language": "es"}, "language"),
])
def test_anything_outside_the_contract_is_refused(env, job_input, reason):
    out = h.handler({"input": job_input})
    assert (out["transcribed"], out["reason"]) == (False, reason)
    assert env.calls == {"download": 0, "fetch": 0}


def test_a_job_returns_the_real_text_one_chunk_and_no_truncation(env):
    h._LOADED.update(env.loaded)
    out = h.handler({"input": JOB})
    assert set(out) == RESULT_KEYS and out["transcribed"] is True and out["reason"] is None
    assert out["text"] == PLAIN and out["word_count"] == 22
    assert out["chunks"] == [{"index": 0, "start": 0.0, "end": 11.0, "text": PLAIN}] and out["chunk_count"] == 1
    assert out["truncated_chunks"] == [] and out["audio_secs"] == 11.0
    assert out["engine_id"] == "cohere-transcribe@cohere-trial-v0.1.0" and out["detected_language"] is None
    assert env.model.calls[0]["max_new_tokens"] == 256 and env.proc.calls[0]["language"] == "en"
    assert out["settings"]["trust_remote_code"] is False and out["settings"]["batch_size"] == h.BATCH_SIZE
    assert out["versions"]["cuda_arch"][-1] == "sm_120" and "cuda_arch_list" in out["versions"]
    assert "gpu_name" in out and out["peak_gpu_mb"] is None


def test_a_piece_that_stops_on_the_length_limit_is_listed_as_truncated(env):
    # the same real ids cut before the end token: generation stopped on the limit
    h._LOADED.update({**env.loaded, "model": FakeModel(JFK["sequence"][:-3])})
    out = h.handler({"input": JOB})
    assert out["transcribed"] is True and out["truncated_chunks"] == [0]


@pytest.mark.parametrize("new, eos, limit", [
    (JFK["sequence"][len(JFK["prompt_ids"]):], 3, False),
    (JFK["sequence"][len(JFK["prompt_ids"]):-1], 3, True),
    (JFK["sequence"][len(JFK["prompt_ids"]):] + [2, 2], 3, False),   # eos then padding
    (JFK["sequence"][len(JFK["prompt_ids"]):], [3, 99], False),
    ([], 3, True),
])
def test_ended_on_limit(new, eos, limit):
    assert h.ended_on_limit(new, eos) is limit


def test_pieces_go_to_generate_in_fixed_batches_and_keep_their_times(env, monkeypatch):
    bounds = [(i * 520000, (i + 1) * 520000) for i in range(20)]  # 20 pieces of 32.5 s
    monkeypatch.setattr(h, "split_pieces", lambda fe, audio: bounds)
    monkeypatch.setattr(h, "_load_audio", lambda path: [0.0] * bounds[-1][1])
    h._LOADED.update(env.loaded)
    out = h.handler({"input": JOB})
    assert [c["pieces"] for c in env.proc.calls] == [[520000] * 16, [520000] * 4]
    assert out["chunk_count"] == 20 and out["chunks"][1]["start"] == 32.5 and out["chunks"][19]["end"] == 650.0
    assert out["text"].startswith(PLAIN) and out["truncated_chunks"] == []


def test_generation_length_uses_the_card_value_only_when_the_hub_sets_none(tmp_path):
    shutil.copy(os.path.join(FIX, "cohere_generation_config.json"), tmp_path / "generation_config.json")
    assert h.generation_length(str(tmp_path)) == ({"max_new_tokens": 256},
                                                  "model card (generation_config.json sets no length)")
    for key in ("max_new_tokens", "max_length"):
        cfg = json.load(open(os.path.join(FIX, "cohere_generation_config.json")))
        (tmp_path / "generation_config.json").write_text(json.dumps({**cfg, key: 448}))
        assert h.generation_length(str(tmp_path)) == ({}, "generation_config.json")


def test_the_hub_generation_config_sets_no_length_beams_sampling_or_repetition():
    cfg = json.load(open(os.path.join(FIX, "cohere_generation_config.json")))
    assert not {"max_new_tokens", "max_length", "num_beams", "do_sample", "temperature", "repetition_penalty",
                "no_repeat_ngram_size"} & set(cfg)
    assert cfg["eos_token_id"] == 3


def test_a_missing_token_is_reason_weights_and_never_reaches_the_model(env, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        AutoProcessor=None, CohereAsrForConditionalGeneration=None))
    import importlib
    importlib.reload(download_models_cohere)
    out = h.handler({"input": JOB})
    assert (out["transcribed"], out["reason"]) == (False, "weights") and h._LOADED == {}


def test_fetch_pins_the_revision_takes_only_the_native_files_and_never_logs_the_token(monkeypatch, tmp_path, caplog):
    import importlib
    dl = importlib.reload(download_models_cohere)
    monkeypatch.setenv("HF_TOKEN", "hf_SECRET_TEST_TOKEN")  # pragma: allowlist secret (test literal)
    seen = {}

    def fake_snapshot(repo, revision, cache_dir, token, allow_patterns):
        seen.update(repo=repo, revision=revision, token=token, files=allow_patterns)
        d = tmp_path / "snap"
        d.mkdir(exist_ok=True)
        with open(d / "model.safetensors", "wb") as fh:
            fh.truncate(dl.WEIGHTS_SIZE)
        return str(d)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=fake_snapshot))
    assert dl.fetch(str(tmp_path)) == str(tmp_path / "snap")
    assert seen["repo"] == "CohereLabs/cohere-transcribe-03-2026"
    assert seen["revision"] == "d552dadc2922ba6f6c1f994f8db904d52dcaf942"  # pragma: allowlist secret (git commit id)
    assert not any(f.endswith(".py") for f in seen["files"]) and "model.safetensors" in seen["files"]

    def failing(*a, **k):
        raise RuntimeError("401 for url https://huggingface.co/... token hf_SECRET_TEST_TOKEN")

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=failing))
    with pytest.raises(dl.WeightsError) as exc:
        dl.fetch(str(tmp_path))
    assert "SECRET" not in str(exc.value) and "RuntimeError" in str(exc.value)


def test_no_transcript_text_url_or_token_reaches_any_log(env, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_SECRET_TEST_TOKEN")  # pragma: allowlist secret (test literal)
    records = []
    handler = logging.Handler()
    handler.emit = lambda r: records.append(r.getMessage())
    h.log.addHandler(handler)
    try:
        h._LOADED.update(env.loaded)
        h.handler({"input": JOB})
        h.handler({"input": {**JOB, "options": {}}})
    finally:
        h.log.removeHandler(handler)
    text = "\n".join(records)
    assert len(records) == 2 and "transcribed language=en chunks=1 truncated=0 words=22" in records[0]
    for leak in ("Americans", "country", "SECRET", "example.test"):
        assert leak not in text


def test_dockerfile_builds_from_its_own_hashed_lock_with_no_weights_and_no_token():
    df = open(os.path.join(ROOT, "Dockerfile.cohere")).read()
    base = open(os.path.join(ROOT, "Dockerfile.decoder")).read().split("FROM ", 1)[1].split("\n", 1)[0]
    assert f"FROM {base}" in df  # same base, by digest
    assert "--require-hashes -r /app/requirements-cohere.txt && pip check" in df
    instructions = [ln for ln in df.splitlines() if ln and not ln.lstrip().startswith("#")]
    assert not any("HF_TOKEN" in ln for ln in instructions)  # the token only ever comes from the endpoint
    assert not any(ln.startswith("RUN") and "download_models_cohere" in ln for ln in instructions)  # no bake
    assert "ARG " not in df and "--build-arg" not in df and "HF_HUB_OFFLINE" not in df


def test_the_lock_is_fully_hashed_and_pins_the_stack():
    lines = [ln for ln in open(os.path.join(ROOT, "requirements-cohere.txt")) if ln.strip() and not ln.startswith("#")]
    assert len(lines) == 131 and all(" --hash=sha256:" in ln for ln in lines)
    pins = dict(ln.split(" ", 1)[0].split("==") for ln in lines)
    assert pins["transformers"] == "5.24.1" and pins["torch"] == "2.8.0" and pins["runpod"] == "1.12.0"
    assert not {"openai-whisper", "nemo-toolkit", "whisperx", "faster-whisper"} & set(pins)


def test_the_licence_record_exists_for_the_model():
    rec = open(os.path.join(ROOT, "THIRD_PARTY_MODELS.md")).read()
    assert rec.startswith("# Third-party models\n\n**Rule")
    assert download_models_cohere.REVISION in rec and "Apache 2.0" in rec and "2026-11-29" in rec
    card = open(os.path.join(ROOT, "licenses", "cohere-transcribe", "README.md")).read()
    assert card.startswith("---\nlicense: apache-2.0\n") and "This model is governed by an Apache 2.0 license." in card


# ── needs the real library: runs inside the image ──

def test_the_handlers_split_equals_the_processors_own_chunking(tmp_path):
    transformers = pytest.importorskip("transformers")
    np = pytest.importorskip("numpy")
    import torch  # noqa: F401  (real torch in the image)

    shutil.copy(os.path.join(FIX, "cohere_preprocessor_config.json"), tmp_path / "preprocessor_config.json")
    fe = transformers.AutoFeatureExtractor.from_pretrained(str(tmp_path), trust_remote_code=False)
    assert type(fe).__module__.startswith("transformers.models.cohere_asr")
    rng = np.random.default_rng(0)
    for secs in (11.0, 30.0, 34.0, 100.0, 247.3):
        n = int(secs * 16000)
        audio = (rng.standard_normal(n) * 0.1).astype(np.float32)
        for q in range(0, n, 16000 * 7):  # a quiet 0.3 s every 7 s, so cuts land in pauses
            audio[q:q + 4800] *= 0.001
        bounds = h.split_pieces(fe, audio)
        ref = fe(audio, sampling_rate=16000, return_tensors="pt")
        assert len(bounds) == len(ref["audio_chunk_index"]), secs
        assert bounds[0][0] == 0 and bounds[-1][1] == n and all(a[1] == b[0] for a, b in zip(bounds, bounds[1:]))
        frames = ref["attention_mask"].sum(dim=1).tolist()
        want = [(e - s + fe.n_fft // 2 * 2 - fe.n_fft) // fe.hop_length for s, e in bounds]
        assert frames == want, secs
        assert all(e - s <= 35 * 16000 for s, e in bounds)


def test_a_generate_result_with_the_wrong_number_of_rows_is_reason_split(env):
    class OneRowShort(FakeModel):
        def generate(self, **kw):
            return super().generate(**kw)[:-1]

    h._LOADED.update({**env.loaded, "model": OneRowShort(JFK["sequence"])})
    out = h.handler({"input": JOB})
    assert (out["transcribed"], out["reason"]) == (False, "split") and out["chunks"] == []


def test_the_licence_folder_holds_the_apache_text_and_says_where_it_came_from():
    folder = os.path.join(ROOT, "licenses", "cohere-transcribe")
    text = open(os.path.join(folder, "LICENSE-Apache-2.0.txt")).read()
    assert text.lstrip().startswith("Apache License\n") and "Version 2.0, January 2004" in text
    assert "END OF TERMS AND CONDITIONS" in text and "Hugging Face" not in text
    src = open(os.path.join(folder, "SOURCE.md")).read()
    assert "transformers-5.24.1.dist-info/licenses/LICENSE" in src and "carries NO copy" in src
