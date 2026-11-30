"""TRIAL Parakeet holes handler (branch trial/parakeet-holes): the five switches. NeMo, torch and the network are
faked as in test_parakeet_handler.py (its fixture and fakes are reused); the model output the fake returns is the
REAL NeMo 3.0.0 Hypothesis for samples/jfk.wav. The real model on CPU is exercised separately in the image
(README of the trial, docs in sermount-web)."""

import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_parakeet_handler as base  # noqa: E402
from test_parakeet_handler import FIXTURE, JOB, _job, env  # noqa: E402,F401  (env is the fixture)

handler_parakeet = base.handler_parakeet


@pytest.fixture
def trial(env, monkeypatch):  # noqa: F811
    """env plus what the switches touch: torch.backends flags and a model whose decoder can be rebuilt."""
    torch = sys.modules["torch"]
    backends = types.SimpleNamespace(cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False)),
                                     cudnn=types.SimpleNamespace(allow_tf32=True, benchmark=False))
    monkeypatch.setattr(torch, "backends", backends, raising=False)
    monkeypatch.setattr(torch, "get_float32_matmul_precision", lambda: "highest", raising=False)
    monkeypatch.setattr(torch, "__version__", "2.12.1+cu129", raising=False)
    monkeypatch.setattr(handler_parakeet, "_TORCH_DEFAULTS", {})
    real_init = base.FakeModel.__init__
    rebuilds = []

    def init(self, fake):
        real_init(self, fake)
        self.cfg.decoding.greedy = types.SimpleNamespace(max_symbols=10)
        self._build("greedy_batch", True)

    def _build(self, strategy, graphs):
        if strategy == "greedy_batch":
            inner = type("GreedyBatchedTDTInfer", (types.SimpleNamespace,), {})(
                decoding_computer=types.SimpleNamespace(allow_cuda_graphs=graphs, cuda_graphs_mode=None))
        else:
            inner = type("GreedyTDTInfer", (types.SimpleNamespace,), {})()
        self.decoding = types.SimpleNamespace(decoding=inner)

    def change_decoding_strategy(self, cfg, verbose=True):
        rebuilds.append((cfg.strategy, cfg.greedy.use_cuda_graph_decoder, verbose))
        self.cfg.decoding = cfg
        self._build(cfg.strategy, getattr(cfg.greedy, "use_cuda_graph_decoder", True))

    monkeypatch.setattr(base.FakeModel, "__init__", init)
    monkeypatch.setattr(base.FakeModel, "_build", _build, raising=False)
    monkeypatch.setattr(base.FakeModel, "change_decoding_strategy", change_decoding_strategy, raising=False)
    env.rebuilds, env.backends = rebuilds, backends
    return env


# ── validation ──

@pytest.mark.parametrize("options, reason", [
    ({}, "options"), (None, "options"), ([], "options"), ("x", "options"), ({"boost": ["Genesis"]}, "options"),
    ({"cuda_graphs": False, "chunk_secs": 300}, "options"),
    ({"cuda_graphs": "no"}, "options.cuda_graphs"), ({"cuda_graphs": 0}, "options.cuda_graphs"),
    ({"strategy": "beam"}, "options.strategy"), ({"strategy": None}, "options.strategy"),
    ({"tf32": 1}, "options.tf32"),
    ({"piece_secs": 600}, "options.piece_secs"), ({"piece_secs": True}, "options.piece_secs"),
    ({"piece_secs": "300"}, "options.piece_secs"),
    ({"slices": []}, "options.slices"), ({"slices": [[5, 3]]}, "options.slices"),
    ({"slices": [[-1, 3]]}, "options.slices"), ({"slices": [[1, 2, 3]]}, "options.slices"),
    ({"slices": [[1, "2"]]}, "options.slices"), ({"slices": [[0, 1]] * 41}, "options.slices"),
    ({"slices": [[0, float("inf")]]}, "options.slices"),
])
def test_each_bad_option_is_refused_by_name_before_any_work(trial, options, reason):
    out = handler_parakeet.handler(_job(options=options))
    assert (out["transcribed"], out["reason"]) == (False, reason)
    assert trial.downloads == [] and trial.fake.restores == []


def test_good_options_are_accepted_and_cleaned():
    assert handler_parakeet.validate_options({"cuda_graphs": False, "strategy": "greedy", "tf32": True,
                                              "piece_secs": 450, "slices": [[1, 2.5]]}) == {
        "cuda_graphs": False, "strategy": "greedy", "tf32": True, "piece_secs": 450, "slices": [[1.0, 2.5]]}


# ── the default path is the production path ──

def test_no_options_touches_neither_the_model_nor_torch_and_calls_the_model_as_production(trial):
    out = handler_parakeet.handler(_job())
    assert out["transcribed"] is True and out["word_count"] == 22
    assert trial.rebuilds == []                                             # no decoder rebuild
    assert (trial.backends.cuda.matmul.allow_tf32, trial.backends.cudnn.allow_tf32) == (False, True)
    call = trial.fake.model.transcribe_calls[0]
    assert set(call) == {"audio", "batch_size", "timestamps", "verbose"}
    assert (call["batch_size"], call["timestamps"], call["verbose"]) == (1, True, False)
    assert out["settings"]["chunk_secs"] == 900 and set(out["settings"]) == base.SETTINGS_KEYS
    t = out["trial"]
    assert t["options"] == {} and t["decoding_strategy"] == "greedy_batch" and t["cuda_graphs_allowed"] is True
    assert (t["tf32_matmul"], t["tf32_cudnn"], t["cudnn_benchmark"]) == (False, True, False)
    assert t["piece_secs"] == 900 and t["torch"] == "2.12.1+cu129" and t["gpu_name"] is None
    assert out["image_tag"] == "parakeet-holes-trial-v0.1.0"


# ── each switch, read back from the model and torch, then put back ──

def test_cuda_graphs_off_rebuilds_the_decoder_and_a_later_plain_job_puts_it_back(trial):
    out = handler_parakeet.handler(_job(options={"cuda_graphs": False}))
    assert trial.rebuilds == [("greedy_batch", False, False)]
    assert out["trial"]["cuda_graphs_allowed"] is False and out["trial"]["decoder_class"] == "GreedyBatchedTDTInfer"
    again = handler_parakeet.handler(_job(options={"cuda_graphs": False}))
    assert len(trial.rebuilds) == 1 and again["trial"]["cuda_graphs_allowed"] is False   # already in effect
    plain = handler_parakeet.handler(_job())
    assert trial.rebuilds[-1] == ("greedy_batch", True, False) and plain["trial"]["cuda_graphs_allowed"] is True
    assert trial.fake.model.attention_calls == [("rel_pos_local_attn", [256, 256])]   # attention set once only


def test_strategy_greedy_is_the_non_batched_decoder(trial):
    out = handler_parakeet.handler(_job(options={"strategy": "greedy"}))
    t = out["trial"]
    assert t["decoding_strategy"] == "greedy" and t["decoder_class"] == "GreedyTDTInfer"
    assert t["cuda_graphs_allowed"] is None                                 # no label-looping computer
    assert out["settings"]["loop_labels"] is False


def test_tf32_sets_both_flags_and_a_plain_job_restores_torchs_defaults(trial):
    out = handler_parakeet.handler(_job(options={"tf32": True}))
    assert (out["trial"]["tf32_matmul"], out["trial"]["tf32_cudnn"]) == (True, True) and trial.rebuilds == []
    out = handler_parakeet.handler(_job(options={"tf32": False}))
    assert (out["trial"]["tf32_matmul"], out["trial"]["tf32_cudnn"]) == (False, False)
    plain = handler_parakeet.handler(_job())
    assert (plain["trial"]["tf32_matmul"], plain["trial"]["tf32_cudnn"]) == (False, True)


def test_piece_secs_reaches_the_cut_and_is_reported(trial, monkeypatch):
    seen = []
    real = handler_parakeet._cut_wav
    monkeypatch.setattr(handler_parakeet, "_cut_wav", lambda p, secs, d: (seen.append(secs), real(p, secs, d))[1])
    out = handler_parakeet.handler(_job(options={"piece_secs": 300}))
    assert seen == [300] and out["settings"]["chunk_secs"] == 300 and out["trial"]["piece_secs"] == 300
    handler_parakeet.handler(_job())
    assert seen == [300, 900]


def test_slices_are_transcribed_alone_with_words_on_the_audio_clock(trial):
    out = handler_parakeet.handler(_job(options={"slices": [[2.0, 9.0], [10.5, 30.0]]}))
    assert out["transcribed"] is True and out["words"] == [] and out["segments"] == []
    s1, s2 = out["slices"]
    assert (s1["start"], s1["end"]) == (2.0, 9.0) and (s2["start"], s2["end"]) == (10.5, 11.0)   # clamped to 11 s
    real = FIXTURE["local256"]["timestamp"]["word"]
    assert [w["start"] for w in s1["words"]] == [round(w["start"] + 2.0, 3) for w in real]
    assert [w["start"] for w in s2["words"]] == [round(w["start"] + 10.5, 3) for w in real]
    assert len(trial.fake.model.transcribe_calls) == 2                      # each slice its own input
    assert out["word_count"] == 44 and out["trial"]["options"]["slices"] == [[2.0, 9.0], [10.5, 30.0]]


def test_no_text_url_or_options_values_reach_the_log(trial):
    handler_parakeet.handler(_job(options={"cuda_graphs": False, "tf32": False}))
    handler_parakeet.handler(_job(options={"slices": [[0.5, 5.0]]}))
    joined = "\n".join(trial.log.messages).lower()
    assert "slices=1" in joined
    for leak in ("americans", "country", "secret-token", "example.test"):
        assert leak not in joined


def test_a_slice_past_the_end_of_the_audio_is_empty_not_reversed(trial):
    out = handler_parakeet.handler(_job(options={"slices": [[20.0, 30.0]]}))
    (s,) = out["slices"]
    assert (s["start"], s["end"], s["words"]) == (20.0, 20.0, []) and trial.fake.model.transcribe_calls == []
