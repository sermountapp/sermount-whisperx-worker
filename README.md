# sermount-whisperx-worker

RunPod Serverless worker with two modes on one image:

- **Align** (the live mode; any input without `"mode"`): tightens Sermount's word timestamps
  with WhisperX forced alignment (wav2vec2: `WAV2VEC2_ASR_BASE_960H` for English,
  `VOXPOPULI_ASR_BASE_10K_ES` for Spanish). **Timing only.** The words come from Sermount's
  stored transcript and go back out unchanged, in the same order, each with new start and end
  times.
- **Transcribe** (`"mode": "transcribe"`, added in v0.2.0 for the transcription bake-off):
  speech to text with word timings, through one of two engines on the same faster-whisper
  large-v3 weights. Nothing in the Sermount app calls it yet. See "Transcribe mode" below.

A second, separate image for the bake-off lives beside it: `Dockerfile.nemo` +
`handler_nemo.py`, transcribe mode only, NVIDIA Parakeet-TDT-0.6B-v3 and Canary-1B-v2. It
shares no file with the live image. See "NeMo trial image" below.

RunPod builds this repo from GitHub. Nothing is built or pushed from a laptop unless the
fallback below is needed.

## Contract (align mode)

Input (`POST /v2/{endpoint_id}/run`, body `{"input": ...}`):

```json
{"audio_url": "https://<short-lived signed URL>",
 "language": "en",
 "words": [{"i": 0, "w": "And", "s": 0.32, "e": 0.51}]}
```

Output (the handler never raises; failures come back as `aligned: false`):

```json
{"aligned": true, "reason": null,
 "words": [{"i": 0, "s": 0.29, "e": 0.47, "score": 0.91}],
 "model": "WAV2VEC2_ASR_BASE_960H", "image_tag": "v0.1.1", "exec_ms": 2140,
 "word_count": 1, "scored_count": 1, "segment_count": 1, "fallback_segments": 0,
 "audio_secs": 11.0}
```

- Output holds exactly the input's `i` values, in input order. No word is added, dropped or
  reordered, and the output carries no word text.
- A word the aligner cannot time keeps its incoming `s`/`e` with `score: null`. If WhisperX's
  words for a segment do not match the input one for one, the whole segment keeps its
  incoming times (counted in `fallback_segments`).
- Words are grouped into segments of at most 30 s of audio, cut at the widest pause.
  Alignment runs one segment at a time (batch size 1).
- `language` is `en` (the default when absent) or `es`; `model` in the output names the
  wav2vec2 model that ran. An input without `"mode"` behaves exactly as it did before v0.2.0
  (`"mode": "align"` is the same thing, spelled out).
- `reason` on failure, one word: `input`, `language` (anything but `en`/`es`),
  `download`, `audio`, `mapping`, `error`.

## Transcribe mode

Input:

```json
{"mode": "transcribe", "audio_url": "https://<short-lived signed URL>",
 "language": "en", "engine": "whisperx",
 "options": {"chunk_size": 30, "batch_size": 16, "vad_onset": 0.5, "vad_offset": 0.363}}
```

- `language` is required, `en` or `es`, and pinned (never detected).
- `engine` is required: `whisperx`, `faster-whisper` or (v0.2.3) `openai-whisper`.
- `options` is optional. Each key overrides one default below, within bounds; a key the
  engine does not take, or a value out of bounds, is `reason: "options"`. The effective
  values come back in `settings`.

| Engine | Option | Default | Bounds |
|---|---|---|---|
| `whisperx` | `chunk_size` | 30 | integer 5..30 (30 is Whisper's window: the ceiling) |
| `whisperx` | `batch_size` | 16 | integer 1..32 |
| `whisperx` | `vad_onset` / `vad_offset` | 0.500 / 0.363 | 0.05..0.95 |
| `faster-whisper` | `condition_on_previous_text` | `true` | `true` / `false` (v0.2.1) |
| `faster-whisper` | `hallucination_silence_threshold` | `null` (off) | seconds 0.5..10.0, or `null` (v0.2.1) |
| `faster-whisper` | `compression_ratio_threshold` | 2.4 | 0.5..5.0 (v0.2.1) |
| both | `model` | `"large-v3"` | `"large-v3"` / `"large-v2"` (v0.2.2) |
| `openai-whisper` | `model` | `"large-v2"` | `"large-v2"` only (v0.2.3) |
| `openai-whisper` | `beam_size` | `null` (greedy) | `null` or integer 1..5 (v0.2.3) |
| `openai-whisper` | `best_of` | `null` | `null` or integer 1..5 (v0.2.3) |
| `openai-whisper` | `condition_on_previous_text` | `true` | `true` / `false` (v0.2.3) |

`model` (v0.2.2) picks the checkpoint and nothing else: every decoding setting above is
the same for either value. It exists for one bake-off question: whisper-1 is large-v2 behind
OpenAI's decoding, and every open run before v0.2.2 used large-v3, so a large-v2 run on this
worker separates "the checkpoint" from "OpenAI's pipeline". `engine_id`, `model` and
`settings.model` all name the checkpoint that ran (`whisperx/large-v2@v0.2.2`). A job without
`model` behaves exactly as v0.2.1 did; the only output difference is `settings.model`.

Output (the handler never raises; failures come back as `transcribed: false`):

```json
{"transcribed": true, "reason": null, "engine": "whisperx",
 "engine_id": "whisperx/large-v3@v0.2.1", "model": "large-v3", "language": "en",
 "segments": [{"start": 0.0, "end": 4.1, "text": "And so, my fellow Americans,"}],
 "words": [{"w": "And", "start": 0.21, "end": 0.38, "score": 0.91}],
 "settings": {"path": "batched", "chunk_size": 30, "...": "every effective setting"},
 "versions": {"whisperx": "3.8.6", "faster-whisper": "1.2.1", "ctranslate2": "4.8.2", "torch": "2.8.0"},
 "image_tag": "v0.2.1", "exec_ms": 2140, "download_ms": 120, "transcribe_ms": 1500,
 "align_ms": 400, "segment_count": 1, "word_count": 22, "scored_count": 22,
 "words_synthesised": 0, "vad_chunks": 1, "audio_secs": 11.0}
```

`reason` on failure: `input`, `language`, `engine`, `options`, `download`, `audio`, `error`.
`engine_id` is the string Sermount stores as the transcript's provenance
(`sermons.transcript_engine`); `versions` is read from the installed packages at runtime.

### The two engines

Both engines load the same weights for a given job. Two checkpoints are baked:

| `model` | Repo (MIT) | Revision | `model.bin` | Directory |
|---|---|---|---|---|
| `large-v3` (default) | `Systran/faster-whisper-large-v3` | `edaa852ec7e145841d8ffdb056a99866b5f0a478` | 3,087,284,237 B, sha256 `69f74147…d4f1` | `/models/faster-whisper-large-v3` |
| `large-v2` (v0.2.2) | `Systran/faster-whisper-large-v2` | `f0fe81560cb8b68660e564f55dd99207059c092e` | 3,086,912,962 B, sha256 `bf2a9746…333a` | `/models/faster-whisper-large-v2` |

The reference decoder's checkpoint (v0.2.3) is not on the Hub: `large-v2.pt` from OpenAI's
CDN, `https://openaipublic.azureedge.net/main/whisper/models/81f7c96c…e524/large-v2.pt`
(the path segment is its sha256, the URL openai-whisper 20250625 pins in `_MODELS`),
3,086,999,982 B, baked to `/models/openai-whisper/large-v2.pt` with a size and sha256
assert. It loads on the first `openai-whisper` job (fp32 weights, about 6.2 GB on the GPU; inference in fp16).

Each is loaded on the first job that asks for it and then kept for the worker; a worker that
only ever sees large-v3 never loads v2. large-v2's directory has no `preprocessor_config.json`,
so faster-whisper keeps its default 80 mel bins (large-v2's; v3 reads 128 from its config),
and whisperx's batched pipeline reads the same value (`feat_kwargs["feature_size"]`, falling
back to 80).

The large-v3 weights: `Systran/faster-whisper-large-v3` (MIT), revision
`edaa852ec7e145841d8ffdb056a99866b5f0a478`, `model.bin` sha256 `69f74147…d4f1`, baked at
build time into `/models/faster-whisper-large-v3`. float16 on GPU, int8 on CPU. A difference
between the two engines is the pipeline, not the model.

**`whisperx` is the BATCHED path** (whisperx 3.8.6, the path WHC's SermonVault runs):

1. Pyannote VAD (the segmentation model shipped in `whisperx/assets`) marks speech, onset
   0.500 / offset 0.363.
2. Speech is merged into chunks of at most `chunk_size` = 30 s. **A stretch of continuous
   speech longer than 30 s is cut inside the speech**, at the point of lowest voice activity
   (pyannote `Binarize(max_duration=chunk_size)`). This is where the "words skipped at chunk
   edges" concern lives: each chunk is decoded on its own, with no text from the chunk before.
3. Chunks are decoded in batches of 16, each exactly once: beam 5, **no temperature
   fallback and no compression-ratio check** (whisperx accepts those options and does not
   apply them on this path), `condition_on_previous_text` false.
4. wav2vec2 forced alignment (the same models as align mode) times every word; `score` is the
   aligner's. **When ANY word in a segment comes back untimed** (no character in the aligner's
   dictionary, e.g. "1961" or a symbol, or the whole segment fails), **every word in that
   segment** keeps its text but gets evenly spread times across the segment and `score: null`,
   counted in `words_synthesised` (ported from WHC). No word is dropped. For Part C: count
   score-null words as present (they are not missing) but exclude them from every timing
   statistic, and report `words_synthesised` beside the missing-word figure.

Chunk size, batch size, onset and offset are whisperx's own defaults (batch 16 is WHC's
production value; whisperx leaves it unset). `options` changes them per job. WHC's re-decode
of looped chunks (its "E2" fix) is NOT ported: this is the plain batched path.

**`faster-whisper` is the SEQUENTIAL path** (faster-whisper 1.2.1,
`WhisperModel.transcribe(word_timestamps=True, vad_filter=True)`):

1. Silero VAD (shipped in `faster_whisper/assets`) drops silence: threshold 0.5,
   min silence 2000 ms, speech pad 400 ms, no max speech length. The speech that remains is
   joined and decoded as one stream.
2. Decoding walks the stream in Whisper's 30 s windows, one after another, **with the
   previous window's text as context** (`condition_on_previous_text` true), beam 5, and the
   temperature fallback (0.0 → 1.0) whenever a window fails the compression-ratio (2.4) or
   log-prob (−1.0) checks.
3. Word times come from Whisper's own cross-attention; `score` is the word probability. No
   wav2vec2 pass.

Every decoding option there is faster-whisper's default except `vad_filter`, which is off by
default and on here. Beam, word timestamps and VAD are fixed. Since v0.2.1 a job may set three
knobs against the sequential decoder's loops (table above). Their defaults are the library's,
so a job without `options` decodes exactly as v0.2.0 did:

- `condition_on_previous_text: false` stops feeding each window the previous window's text.
  That feedback is how one looped phrase keeps repeating: on sermon 44 (2026-11-19) this path
  wrote "I want a car." five times at 662 s and "It's gone off on me." four times at 899 s,
  where whisper-1 and whisperx have neither.
- `hallucination_silence_threshold` (seconds) skips a silence longer than this when the
  segment around it looks hallucinated. It needs word timestamps, which this path always has.
- `compression_ratio_threshold` lower makes the temperature fallback re-decode a repetitive
  window sooner.

If loops survive `condition_on_previous_text: false`, the next variant is WHC's "E2" re-decode
(not ported).

**`openai-whisper` is the REFERENCE decoder** (v0.2.3, openai-whisper 20250625, the
bake-off's reference-decoder probe): OpenAI's own Python package on the original PyTorch
large-v2 checkpoint, the decoder the `whisper-1` API descends from. No CTranslate2, no VAD:

1. 30 s windows walked in order, each prompted with the previous window's text
   (`condition_on_previous_text`), the package's temperature fallback
   `(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)` triggered by `compression_ratio_threshold` 2.4 or
   `logprob_threshold` -1.0, `no_speech_threshold` 0.6. fp16 on CUDA, fp32 on CPU.
2. Word times by DTW over the cross-attention of large-v2's alignment heads
   (`word_timestamps=True`); `score` is the word probability. The checkpoint is loaded by
   path, which in openai-whisper leaves the alignment heads unset, so the handler sets
   them explicitly from the package's own `_ALIGNMENT_HEADS["large-v2"]`.
3. Only four options are bounded (table above). `beam_size`/`best_of` `null` is the
   Python API default (greedy); `5`/`5` is the package CLI's default. Every other setting
   is the installed package's own default, read from `whisper.transcribe`'s signature at
   run time and echoed in `settings` (`temperature`, the thresholds,
   `hallucination_silence_threshold`, `clip_timestamps`, ...).
4. `settings` also carries the evidence the probe is after: `fallback_segments` (segments
   decoded at temperature > 0), `compression_ratio_max`, `avg_logprob_min`.

It is decoded from the same 16 kHz float32 array as the other engines
(`whisperx.load_audio` runs the identical ffmpeg command and scaling as
`whisper.audio.load_audio`). `verbose=None`, so the package prints nothing (no progress
bar, no language line: the language is always given). `versions` for this engine reports
`openai-whisper`, `torch` and `numba`.

Part B makes both paths runnable. It decides nothing: the bake-off's Part C measures missing
words for each against hand-checked reference transcripts.

### Privacy (transcribe mode)

A transcribe result **carries the transcript text**: it is the point of the mode. Logs still
carry counts and timings only. RunPod keeps a job's output for a while after it finishes, so
a transcribe job's text sits in RunPod's `/status` result until it expires. The trial runs on
its own endpoint, never the live alignment endpoint.

## Privacy

- The audio is downloaded into a temp dir that is deleted in a `finally`, on success and on
  every failure.
- Logs carry counts and timings only: never words, text, or URLs. WhisperX's own logger
  (which prints segment text on an alignment miss) is silenced, and the RunPod SDK runs at
  `RUNPOD_LOG_LEVEL=INFO` (its default, DEBUG, logs every handler output).
- No network volume. Model weights (two wav2vec2 aligners, faster-whisper large-v3, the two
  VAD models inside their packages) and NLTK sentence data are baked into the image at build
  time; a worker never downloads anything except the audio it is given.
- RunPod itself keeps a job's input and output for a while after it finishes (the `/status`
  result). In align mode the input holds the word list and a signed URL that expires, and the
  output holds no text. In transcribe mode the output holds the transcript (see above).

## Endpoint settings (RunPod console)

New Endpoint → Serverless → **GitHub repo** `sermountapp/sermount-whisperx-worker`,
branch `main`, Dockerfile path `Dockerfile`.

| Setting | Value |
|---|---|
| GPU | cheapest 16 GB or 24 GB tier offered (e.g. 16 GB A4000/A4500 or 24 GB L4/A5000 class) |
| Min workers (active) | 0 |
| Max workers | 2 |
| Idle timeout | default |
| Execution timeout | 1200 s |
| FlashBoot | on |
| Network volume | none |
| Environment variables | none needed |

**Transcription trial endpoint (v0.2.0):** a second endpoint, never the live one. Same
settings, except a 24 GB GPU (large-v3 in float16 plus a wav2vec2 aligner) and an execution
timeout sized to a full sermon. A push to `main` builds and redeploys the endpoint that
tracks `main` (see "Shipping a new version"), so decide which branch each endpoint tracks
before v0.2.0 reaches `main`. The image grows by about 3.4 GB (large-v3 plus the Spanish
aligner), which every cold start and every build pays.

**v0.2.2 (large-v2 baked as well):** about +3.1 GB on the image, which every build and cold
start of an endpoint built from this branch pays. `download_models.py` is shared with the live
aligner's `Dockerfile`, so the v2 bake would reach the LIVE image too, but only if this branch
reaches `main`; the live endpoint tracks `main` and this lane never merges there.
**v0.2.3 (the reference decoder):** about +3.1 GB more (`large-v2.pt`) plus about 0.2 GB of
packages, so roughly 19.7 GB. Reference decoding is sequential and slow next to
faster-whisper: minutes, not seconds, for a 15-minute sermon (beam 5 / best_of 5 slower
still), so the trial endpoint's **execution timeout is 3600 s** from v0.2.3 (was 1200 s).
v0.2.3 RunPod build on `sermount-whisperx-trial`: _not run yet_ (record time and size here,
same 25-minute rule).
v0.2.2 RunPod build on `sermount-whisperx-trial`: _not run yet_ (record time and size here;
the same 25-minute rule as the NeMo image: past 25 minutes, two-stage build before any retry).

The trial endpoint exists: `sermount-whisperx-trial`, cloned from the live endpoint and built
from branch `feat/transcribe-mode` @ `761ae25`. The live endpoint still tracks `main`.
The RunPod GitHub build ran 2026-11-19 20:04-20:16 UTC: 12 minutes, inside the 30-minute cap
(**that open question is closed**), a 13.3 GB image, model bake 21 s. Baked:
`faster-whisper-large-v3`, `nltk_data`, and both wav2vec2 bundles.

After the endpoint exists, create an API key scoped to this endpoint. It goes into the
Render **worker** service as `RUNPOD_API_KEY` (`sync: false`) together with
`RUNPOD_ALIGN_ENDPOINT_ID`. Never into the web service, a file, or a chat.

## Shipping a new version

What starts a build, as far as it is known (2026-10-08):

- **The first build** starts on its own once the endpoint is connected to the repo. RunPod's
  docs say the image is built "automatically" on deploy; in practice the console showed "Push
  a commit to main to start a build" while the repo was empty, and the build started on the
  first push to `main`, before any release existed.
- **Later updates:** RunPod's docs say pushes do *not* update the endpoint ("they won't
  automatically be pushed to your endpoint... create a new release"), and that a new commit
  plus a release becomes the active build and supersedes a rollback. The console wording
  suggests a push to `main` builds. These disagree and the next change settles it: push the
  commit, then look at the endpoint's **Builds** tab *before* publishing a release. If a
  build started, a push deploys; if not, the release does. Record the answer here.
- **What a release does for us either way:** it is the version label. Its tag matches
  `IMAGE_TAG` in `handler.py`, which every response reports as `image_tag`, so the Owner
  Console shows which worker version aligned each sermon.

Steps:

1. Bump `IMAGE_TAG` in `handler.py` to the new tag (for example `v0.1.1`) and commit to `main`.
2. Push. Check Builds (see above).
3. GitHub → Releases → Draft a new release → tag `v0.1.1` on `main` → Publish.
4. RunPod console → the endpoint → Builds: wait for Building → Testing → Completed. Workers
   roll over to the new build on their own.
5. Run the console test (below) and check `image_tag` in the output.

**Live tag:** `v0.1.0` (release published 2026-10-08, `main` @ `6a05942`). Update this line
on every release.

## Rolling back

1. RunPod console → endpoint → Builds → the previous build's `⋯` menu → **Rollback**. The
   endpoint stays there until a newer build becomes active (see "Shipping a new version").
2. If old workers keep serving, scale workers to 0 (or delete the running workers) so they
   restart on the rolled-back build.
3. Fix forward with a new version; do not move or delete existing tags.

On the Sermount side the faster rollback is the app's `ALIGNMENT_ENABLED` flag on the
Render worker: off means no requests reach this endpoint at all.

## Console test

`test_input.json` aligns `samples/jfk.wav` (11 s, JFK's 1961 inaugural address, a US
government work in the public domain) from deliberately rough word times. Paste its
contents into the endpoint's **Requests** tab and run. Expect `aligned: true`, 22 words, and
times that move by tens to hundreds of milliseconds.

Result of the first console run (2026-10-08, build of `main` @ `6a05942`, `v0.1.0`):

```text
status: COMPLETED   delayTime: 15705 ms (cold start)   workerId: [redacted]
output: aligned: true, 22/22 words scored, image_tag: v0.1.0, exec_ms: 1305
```

First real sermon on staging (sermon 44, 2026-10-08): 2712 of 2734 word starts moved,
median shift 17 ms, p95 391 ms, execution 9.4 s, queue delay 1.1 s. It ran on the
24 GB PRO 6000 MIG tier because the 16 GB tier was low on supply.

## Local checks

```bash
python -m pytest -q tests          # shape tests for both modes; WhisperX, faster-whisper, torch and network are faked
```

Before the first release the real aligner ran (no mocks, `--network none`, so nothing was
downloaded at runtime) in a CPU container built from the same `requirements.txt`:

- `test_input.json` clip: 22/22 words scored, one segment, temp dir removed.
- JFK clip repeated 6 times as a 71 s 64 kbps MP3, every word start jittered by up to ±0.5 s,
  one start == end row: 132/132 scored in 3 segments, 0 fallback segments, median start error
  262 ms in, 7 ms out (p95 35 ms, max 77 ms), every `i` preserved, collapsed row re-timed.
  Align time on CPU was 7.3 s for 71 s of audio; GPU is expected to be far faster.

v0.2.0 ran for real (no mocks) on 2026-11-19, using the v0.1.1 image's own packages with
`download_models.py` baked into a volume and the jobs run with `--network none`. That was a
CPU under amd64 emulation on a Mac, int8, so the times only show that it runs, not how fast:

| Job | Result |
|---|---|
| align, en, `test_input.json` | 22/22 scored, `WAV2VEC2_ASR_BASE_960H` |
| align, es, 17 s synthetic Spanish clip, rough times | 28/28 scored, `VOXPOPULI_ASR_BASE_10K_ES` |
| transcribe `whisperx`, en, jfk.wav | 22 words, 22 scored, 1 VAD chunk, text exact |
| transcribe `whisperx`, en, `chunk_size: 5` | 22 words, 3 VAD chunks; a chunk edge put a full stop mid-sentence ("ask not. what") |
| transcribe `faster-whisper`, en, jfk.wav | 22 words, 22 scored, text exact |
| transcribe `whisperx` / `faster-whisper`, es clip | 29 / 28 words; both mishear the synthetic voice in different places |

The Spanish clip was made with macOS text-to-speech and is not committed. It only shows that
the Spanish models load and run; it says nothing about accuracy.

**First GPU run** (2026-11-19, trial endpoint, RTX 4090, `compute_type` float16,
`samples/jfk.wav`, 11 s). Versions reported: ctranslate2 4.8.2, faster-whisper 1.2.1,
torch 2.8.0, whisperx 3.8.6. CTranslate2 found cuDNN on the GPU (**the cuDNN open question
is closed**):

| Job | Result |
|---|---|
| transcribe `faster-whisper`, en | 22 words, text exact, transcribe_ms 641, exec_ms 7678 (first load), delayTime 13557 (cold start) |
| transcribe `whisperx`, en, defaults | 22 words, text exact, 1 VAD chunk, 2 segments, transcribe_ms 745, align_ms 169, exec_ms 8059 |
| transcribe `whisperx`, en, `chunk_size: 5` | 22 words, text exact, 3 VAD chunks, cut at "ask not \| what your country", no word dropped, align_ms 243 |

v0.2.1 ran for real on the same CPU setup, `samples/jfk.wav`, `faster-whisper` with
`condition_on_previous_text: false`, `hallucination_silence_threshold: 2.0`,
`compression_ratio_threshold: 1.8`, and again with no options: both 22 words, text exact,
`settings` echoing each value. faster-whisper 1.2.1 accepted all three arguments.

The stray full stop the CPU run put at that `chunk_size: 5` cut ("ask not. what") did not
appear on the GPU (float16, not int8). Punctuation at a chunk edge is not stable across
runs or compute types, so it is not evidence either way.

**Timings rule (user decision, bake-off brief).** Word times from the sequential path
(Whisper's own cross-attention) are not good enough for cuts. On jfk.wav it timed "ask" at
2.26-3.52 s (1.26 s, swallowing the pause before it), where the wav2vec2 aligner gave
3.548-3.788 s (0.24 s); and "And" at 0.0 where the aligner gave 0.421. So whichever engine
wins on text, Edit Mode's word timings keep coming from the aligner (align mode).

v0.2.2 ran for real (no mocks) on 2026-11-27: `docker build -f Dockerfile` locally in 17.5 min
(pip 326 s, bake 238 s with BOTH sha256 asserts passing, export 476 s; the weights layer went
from about 3.9 to 6.95 GB), then jobs in that image with `--network none`, jfk served on
loopback, CPU int8 (amd64 emulation, so times only show it runs):

| Job | Result |
|---|---|
| whisperx, default | `whisperx/large-v3@v0.2.2`, 22 words, 22 scored, text exact |
| whisperx, `model: large-v2` | `whisperx/large-v2@v0.2.2`, 22 words, 22 scored, text exact |
| faster-whisper, default | `faster-whisper/large-v3@v0.2.2`, 22 words, text exact |
| faster-whisper, `model: large-v2` | `faster-whisper/large-v2@v0.2.2`, 22 words, text exact |
| `model: large-v1` | `reason: "options"` |
| align job carrying a stray `model` key | aligned, `WAV2VEC2_ASR_BASE_960H` (align mode ignores it) |

The loaded models read back n_mels 128 (v3) and 80 (v2), with v2's `feat_kwargs` empty, as
the source said. No temp dir was left. The captured log held no transcript word and no part
of the URL.

v0.2.3 ran for real (no mocks) on 2026-11-27: `docker build -f Dockerfile` locally in 21.4 min
(pip 321 s with `pip check` clean on the new pins and the openai-whisper sdist build; bake
378 s, all three checkpoints' size/sha256 asserts passing; export 581 s; layers 8.4 GB packages
+ 10 GB weights). Then `openai-whisper` on jfk with `--network none`, CPU fp32 (amd64 emulation;
large-v2 in fp32 peaks around 10 GB on load, so Docker needed 12 GB):

| Profile | Result |
|---|---|
| default (greedy) | `openai-whisper/large-v2@v0.2.3`, 22 words, 22 scored, text exact, fallback_segments 0 |
| `beam_size 5, best_of 5` (CLI) | 22 words, 22 scored, text exact, fallback_segments 0 |
| `condition_on_previous_text false` | 22 words, 22 scored, text exact, fallback_segments 0 |

The loaded model's alignment-head mask equals the package's decoded large-v2 table exactly (23
heads), not the 320-head default a load by path would have left. `settings` echoed the installed
package's defaults (temperature tuple, 2.4 / -1.0 / 0.6). No temp dir left; the captured log held
no transcript word and no part of the URL. On the GPU the weights stay fp32 (about 6.2 GB;
fp16 is applied per operation), so the 24 GB tier has room.

## NeMo trial image

Bake-off lane 2026-11-27 (`docs/bake-off-nemo-lane-brief.md` in sermount-web). A second image
in this repo, built from **`Dockerfile.nemo`**, for its own RunPod endpoint
(`sermount-nemo-trial`). Nothing in `Dockerfile`, `handler.py`, `requirements.txt` or
`download_models.py` changes, so the live aligner and the whisperx trial image are untouched.

| File | What it is |
|---|---|
| `Dockerfile.nemo` | Same base as `Dockerfile` (by digest), own venv on the base's Python **3.12.14** |
| `requirements-nemo.txt` | Full lock, installed `--no-deps` then `pip check` |
| `handler_nemo.py` | Transcribe mode only; holds the model pins (`MODELS`) |
| `download_models_nemo.py` | Build-time bake: download, check size + sha256, unpack, drop the archive |
| `tests/test_nemo_handler.py` | Shape tests; the fake model returns the real fixture below |
| `tests/fixtures/parakeet_jfk_hypothesis.json` | NeMo 3.0.0's own Parakeet output for `samples/jfk.wav` |

### Why a second image

NeMo 3.0.0's tested stack is torch 2.12; the live image's lock is torch 2.8.0 on Python 3.11
(whisperx 3.8.6). One lock cannot hold both, and a trial must not put the live alignment
image at risk. (NeMo 3.0.0's PyPI metadata itself only asks for Python 3.10+ and torch 2.6+.)

### Contract

Same input and output as transcribe mode above, so `scripts/trial_transcription.py` reads
both images the same way:

```json
{"mode": "transcribe", "audio_url": "https://<short-lived signed URL>",
 "language": "en", "engine": "parakeet-tdt-0.6b-v3", "options": {"attention": "local"}}
```

- An input without `"mode": "transcribe"` is refused with `reason: "mode"`: this image never
  aligns.
- `engine` is `parakeet-tdt-0.6b-v3` or `canary-1b-v2`; `language` is `en` or `es`, required
  and pinned.
- Output keys are exactly v0.2.1's transcribe keys (`words_synthesised` 0, `align_ms` 0,
  `scored_count` 0) plus **`detected_language`, always `null`**: on NeMo 3.0.0 neither model's
  output carries a language, so `settings.language_source` is `"job"`. Every word has
  `"score": null` (NeMo timestamps carry no per-word probability).
- `engine_id` = `<engine>@<hub revision[:10]>@nemo-v0.1.2`; `image_tag` = `nemo-v0.1.2`
  (v0.1.1 added Parakeet's `chunk_secs`, `boost` and `boost_alpha`; v0.1.2 changes only how
  `chunk_secs` cuts and which attention its pieces run, below).
- `reason` on failure, one word: `input`, `mode`, `language`, `engine`, `options`,
  `download`, `audio` (ffmpeg could not decode it, or zero length), **`timestamps`** (the
  model returned no word or segment timings: a failure, never an empty transcript marked
  transcribed), `error`.

| Engine | Option | Default | Bounds |
|---|---|---|---|
| parakeet | `attention` | `"local"` | `"local"` / `"full"` |
| parakeet | `att_context` | 256 | int 64..1024 (the `[n, n]` local context; ignored when `full`) |
| parakeet | `chunk_secs` | `null` | `null` or int 120..900 (v0.1.1; quiet cuts, job's attention since v0.1.2) |
| parakeet | `boost` | `[]` | list of 0..500 printable strings, 1..64 chars each, no newline (v0.1.1) |
| parakeet | `boost_alpha` | 0.0 | 0.0..5.0; 0.0 = no boosting (v0.1.1) |
| canary | `beam_size` | 1 | int 1..5 (Canary refuses the three v0.1.1 options: `reason: "options"`) |

#### v0.1.2: pieces keep the job's attention, cuts land in pauses (Parakeet only)

Bake-off lane `docs/bake-off-parakeet-long-audio-brief.md` in sermount-web, Part 1. Why: one
77-minute pass at local 256 ran out of memory on a 24 GB card (sermon 38, 2026-11-28).

- `chunk_secs` no longer forces full attention: every piece runs the job's `attention` /
  `att_context` (default local 256), and the model's attention changes at most once per job.
- Each cut is the middle of the quietest 0.3 s stretch (lowest energy on the 16 kHz samples,
  10 ms hops) inside the last 20 s before the `chunk_secs` boundary, counted from the previous
  cut; pieces are at most `chunk_secs` long, no overlap, no dropped samples
  (`settings.chunk_cut_mode: "quiet"`).
- `settings.piece_peak_gpu_mb` (the job's peak after each piece) and `piece_allocated_gpu_mb`
  (memory still held after each piece) show whether memory grows piece over piece.

**Rows scored before v0.1.2 with `chunk_secs`** (the bake-off's `parakeet-chunk480` and
`parakeet-boost1-chunk480`) used fixed cuts at exact multiples AND full attention; they are
not comparable with v0.1.2 pieces at local attention.

Local check of v0.1.2 (2026-11-28, Mac, amd64 emulation, CPU, `--network none`, the built
image's own `/app/handler_nemo.py`, `samples/jfk.wav`):

- Build 29.0 min end to end (the pip layer was not cached: pip 331 s with `pip check` clean,
  bake 508 s with both sha256s matched, export 551 s, unpack 341 s).
- No `chunk_secs`: 22 words, text exact. `chunk_secs: 120` through `handler()`: one piece,
  no cut, text exact, `image_tag: nemo-v0.1.2`.
- Forced pieces below the 120 s bound (`transcribe_parakeet` called directly), local 256:
  5 s gives cuts `[0.15, 3.05, 4.86, 5.01, 8.03]` (2 silent pieces), 8 s gives `[0.15, 3.05]`.
  Every cut falls between words, and all 22 words come back in order with the right times.
  Each piece still ends with a full stop and starts with a capital ("Americans. Ask"), so the
  raw text differs from one pass at the cuts, as it did in v0.1.1. Pieces this short exist
  only below the bound: from 120 s up, a piece is at least `chunk_secs` - 20 s long.
- The GPU fields are `null` on CPU. Whether memory is flat across pieces is measured on the
  first real multi-piece job (`piece_peak_gpu_mb`, `piece_allocated_gpu_mb`).

#### v0.1.1: chunked full attention and phrase boosting (Parakeet only)

Bake-off lane `docs/bake-off-parakeet-tuning-brief.md` in sermount-web, Part 1.

**`chunk_secs`.** `null` is v0.1.0's one pass. An integer cuts the decoded 16 kHz WAV into
consecutive pieces of that length (the last one shorter; one piece when the audio is not
longer), transcribes each with **full attention** whatever `attention`/`att_context` say,
shifts every word and segment by its piece's start, and joins them in order. There is **no
overlap**: a word spoken across a cut can be split or lost, so the cut times come back in
`settings.chunk_cuts` and a miss at a cut can be told from any other. A piece with no words
(silence) is counted in `settings.empty_chunks`; the job fails with `timestamps` only if no
piece has words. Full attention grows with the square of the piece length: the model card's
24 min on 80 GB puts a 480 s piece near 9 GB at most, inside a 24 GB card;
`settings.peak_gpu_mem_mb` measures it on the first real job. On `samples/jfk.wav` with 5 s
pieces (CPU, 2026-11-27): 3 pieces, cuts `[5.0, 10.0]`, all 22 words in order with the right
times, but each piece ends with a full stop and starts with a capital ("ask not. What",
"your Country."), so the raw text differs from one pass at the cuts.

**`boost` / `boost_alpha`.** NeMo 3.0.0's GPU phrase boosting (a boosting tree fused into the
greedy decoder; no retraining). It works only on the batched TDT decoder with label looping,
which is what Parakeet v3 ships (`strategy: greedy_batch`); plain `greedy` refuses it. The
restored checkpoint's decoding config has **no `boosting_tree` key**, so the handler adds the
whole block, `{key_phrases_list, context_score: 1.0, depth_scaling: 2.0}` (NeMo's TDT
defaults), plus `boosting_tree_alpha`, to a copy of the config saved at restore, then calls
`change_decoding_strategy`. It rebuilds only when the (list, alpha) pair differs from the
worker's; an empty list or alpha 0 goes back to the saved plain config. Matching is
case-sensitive in 3.0.0, so send the spelling you want written. **The list travels in the
job input and is never logged or echoed back**: `settings` carries only `boost_count`.
Calibration on jfk (CPU, 2026-11-27): `["Americans"]` at 1.0 leaves the text and every
timestamp unchanged; a wrong spelling, `["Amerigans"]`, changes nothing at 1.0-4.0 and
replaces the correct word at **5.0 in one run of two** (the same job twice gave different
answers there). Treat 5.0 as unsafe; the bake-off scores 1.0 and 2.0.

Parakeet `settings` (v0.1.1) also carry: `chunk_secs`, `chunks`, `chunk_cuts`, `empty_chunks`,
`boost_count`, `boost_alpha`, `boost_applied` (boosting active for this job),
`boost_applied_this_job` (the decoder was rebuilt for it), `boost_context_score`,
`boost_depth_scaling`, `decoding_strategy` (as configured) and `loop_labels` (true when the
TDT label-looping decoder is in use, the only path that takes boosting). v0.1.2 adds `chunk_cut_mode`, `piece_peak_gpu_mb` and
`piece_allocated_gpu_mb`.

### The two engines

Pins (checked 2026-11-27 against the Hub's `x-repo-commit` / `x-linked-etag`, then sha256 of
the full download; both models CC-BY-4.0):

| Engine | Hub revision | `.nemo` | sha256 |
|---|---|---|---|
| `nvidia/parakeet-tdt-0.6b-v3` | `541d1f99c6b0c3cd0b11a95167540bb8edefd82b` | 2,509,332,480 B | `3cbdc858…d10d` |
| `nvidia/canary-1b-v2` | `d455706339a6b32e1aa40f82c713a482a0c938e2` | 6,358,958,080 B | `ae5ef1bf…1094` |

The bake unpacks each archive into `/models/<engine>/` and deletes it; the handler restores
with `SaveRestoreConnector.model_extracted_dir`, so a cold start never re-extracts 6.4 GB
into the container disk. Each model loads on its first job and stays loaded for the worker:
there is no preload, so **the first job on a cold worker pays the restore** (FlashBoot
snapshots a worker with no model loaded). For engine speed the bench reads `transcribe_ms`,
never `exec_ms`, which includes download, decode and that first restore.
Every checkpoint is a plain tensor dict and loads with torch 2.12's default
`weights_only=True`; nothing overrides it (no `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD`).

**Parakeet-TDT-0.6B-v3** (FastConformer encoder, TDT decoder, greedy). Word times come from
the TDT decoder. Local attention (`rel_pos_local_attn`, `[att_context, att_context]`) is the
default because full attention is bounded by audio length (the model card: about 24 min on an
80 GB A100) and sermons run 30-60 min. The handler changes the attention model only when a
job asks for a different one than the worker already has, so a run of default jobs applies it
once per process; `settings.attention_changed_this_job` says which job did. Punctuation stays
attached to its word (`"so,"`).

**Canary-1B-v2** (FastConformer encoder, Transformer decoder). Always called with
`source_lang` = `target_lang` = the job language: transcription, never translation. Its
`.nemo` carries a second, CTC model (`timestamps_asr_model_*`, 2.5 GB); with
`timestamps=True` NeMo force-aligns the decoder's text with it to get word and segment
times, and, for a single file, cuts long audio into 30-40 s chunks with 1 s overlap and
merges them (`settings.timestamp_model_present`, `long_form_chunking`, `word_timing`).
Without that model NeMo would fall back to decoder timestamp tokens and no chunking; the
settings say so if it ever happens.

`settings` also carries `peak_gpu_mem_mb` (`torch.cuda.max_memory_allocated` for the job),
`device`, and `restored_from`.

### Privacy (NeMo image)

The same rules as the rest of this README: audio in a temp dir deleted in a `finally`; logs
carry counts and timings only. NeMo resets its own logger to INFO when imported, so the
handler pins `nemo_logger`, `nemo` and Lightning's loggers to WARNING after the import and
again after each restore; urllib3 is at WARNING. ffmpeg's stderr is discarded. The image is
offline at runtime (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, set after the bake), and
`WANDB_MODE=disabled`: the NeMo `[asr]` extra pulls wandb, tensorboard, opentelemetry and
nv-one-logger as hard dependencies, which stay in the lock for `pip check` and never run.

### Endpoint settings (RunPod console)

New Endpoint → Serverless → GitHub repo `sermountapp/sermount-whisperx-worker`, branch
**`feat/transcribe-mode`**, **Dockerfile path `Dockerfile.nemo`**, name `sermount-nemo-trial`.

| Setting | Value |
|---|---|
| GPU | 24 GB **Ada or Ampere only** (RTX 4090, L4, A5000/A10). **No Blackwell** (RTX PRO 6000, 5090: sm_120) |
| Min workers (active) | 0 |
| Max workers | 2 |
| Execution timeout | sized to a full sermon (start at 1800 s; read the first job's time) |
| FlashBoot | on |
| Network volume | none |
| Environment variables | none needed |

**Why no Blackwell.** The lock's torch is `2.12.0+cu126`, built for sm_50..sm_90 only. On
2026-11-27 RunPod gave the first workers an RTX PRO 6000 Blackwell MIG 1g.24gb (sm_120): torch
could not initialise CUDA ("no kernel image is available for execution on the device"), the
RunPod SDK's fitness check failed, and the workers restarted in a loop while `/health` still
showed them ready and idle, so the job sat in the queue. The fix was the GPU pool above, not
the image. Weights are about 9 GB in fp32 (Canary 1B + its CTC model + Parakeet 0.6B), so
24 GB holds both. **Follow-up if NeMo wins:** a cu128+ lock (torch 2.11.0+cu128 or
2.12.1+cu129) so the image runs on any GPU RunPod hands out. The whisperx images are already
safe there: their torch 2.8.0 is a cu128 build.

**Build size and the 30-minute cap.** Expected about 20 GB reported (base + a 7.6 GB venv +
8.9 GB of unpacked weights), against the whisperx trial image's 13.3 GB in 12 minutes. If the
first RunPod build runs past **25 minutes** or fails on the cap, the next step is a two-stage
build, before any retry (planner decision 2026-11-27). Record the real build time and image
size here:

- RunPod build of `ab2d355` (2026-11-27, endpoint `sermount-nemo-trial`, Dockerfile path
  `Dockerfile.nemo`): **green**, about 11 min build + 2.5 min push, **17.61 GB** image (38
  layers). pip 143 s with `pip check` clean; bake 24 s, both sha256s matched and Canary's
  `timestamps_asr_model_*` members present. Under the 25-minute line: single stage stands.
- RunPod build of `8bd5f73` (nemo-v0.1.1, 2026-11-27): **green**, about 8 min build (dependency
  layers cached) + about 11 min push, **17.61 GB** image.

### Local checks (NeMo image)

```bash
python -m pytest -q tests/test_nemo_handler.py   # NeMo, torch and the network faked; ffmpeg real if installed
docker build --platform linux/amd64 -f Dockerfile.nemo -t sermount-nemo-trial:local .
```

Both ran on 2026-11-27 on a Mac (amd64 emulation, CPU, so times show it runs, not how fast):

- **Shape tests:** 42 in `tests/test_nemo_handler.py` (100 with the existing two files).
  Eleven mutations (NeMo logger left at INFO, Canary target language "en", empty word list
  accepted, attention re-applied every job, `detected_language` dropped, restore
  re-extracting the archive, temp dir kept, an extra output key; then, from the planner's
  review, a bool accepted as a numeric option, words with no segment list accepted, the tar
  "data" filter dropped) each fail a test.
- **Image build:** 19.4 min end to end. pip install 374 s, model bake 233 s (both sha256s
  matched, both archives unpacked: `/models/parakeet-tdt-0.6b-v3` 2.4 GB,
  `/models/canary-1b-v2` 6.0 GB), export 451 s. New layers: venv 7.98 GB + weights 8.87 GB =
  16.9 GB uncompressed on top of the base. `pip check` clean.
- **Real jobs in the built image, `--network none`**, `samples/jfk.wav` served on loopback,
  `handler_nemo.handler` called directly:

  | Job | Result |
  |---|---|
  | parakeet, default (local 256) | 22 words, 1 segment, text exact; 50.8 s, of which ~45 s the first restore on CPU |
  | parakeet, default again | 22 words, 2.9 s, `attention_changed_this_job: false` |
  | parakeet, `attention: full` | 22 words, 3.5 s, `rel_pos` `[-1, -1]` |
  | an align-shaped input | `transcribed: false`, `reason: "mode"` |
  | a non-audio file | `reason: "audio"` |

  No temp dir left behind. Every log line captured from the run (handler, NeMo, Lightning,
  ffmpeg) was searched for the transcript's words, the URL's token, path and host: none
  found. NeMo still prints model-config dumps at WARNING on restore; they hold no text.
- **Canary was not run locally:** Canary plus its CTC timestamp model is killed by OOM in
  Docker's 7.75 GB here. Its first real job is on the RunPod endpoint; read
  `settings.timestamp_model_present` and `long_form_chunking` in that output.

### Changing the lock

Re-resolve the whole lock, never one line: in a `python:3.12-slim` linux/amd64 container,
`pip install --dry-run --ignore-installed --report report.json --extra-index-url
https://download.pytorch.org/whl/cu126 "nemo-toolkit[asr,cu12]==3.0.0" "runpod==1.12.0"
requests`, write every `install` entry as `name==version`, and replace the `torch` line with
the cu126 wheel URL and its sha256 (the only package not on PyPI). The `cu12` extra is NeMo's
own pin; without it the resolver takes torch 2.15.0 with CUDA 13 wheels, which the base's
CUDA 12.8 cannot run.

## Fallback: RunPod's builder rejects the image

The GitHub builder caps the docker build step at 30 minutes and images at 80 GB. If the
build times out or fails on size, build here and push to GHCR, then point the endpoint at
the image instead of the repo:

```bash
docker buildx build --platform linux/amd64 -t ghcr.io/sermountapp/sermount-whisperx-worker:v0.1.0 --push .
```

## Pins

- Base image: `runpod/base:1.4.0-cuda1281-ubuntu2204`, pinned by digest in the Dockerfile.
- Python 3.11 venv, every package pinned in `requirements.txt` and installed with
  `--no-deps`, then `pip check`. The lock was resolved for linux/amd64 + Python 3.11 from
  `whisperx==3.8.6 torch==2.8.0 torchaudio==2.8.0 runpod==1.12.0 requests`. v0.2.3 added
  `openai-whisper==20250625` (an sdist, built at image build) and its dependencies not
  already pinned: `more-itertools==11.2.1`, `numba==0.68.1`, `llvmlite==0.50.0`,
  `tiktoken==0.14.0`. Resolved against the whole lock with nothing else moving.
  `tiktoken` reads Whisper's vocabulary from files inside the package, never the network.
- To change a version, re-resolve the whole lock the same way (in a `python:3.11-slim`
  linux/amd64 container with `pip install --dry-run --report`), never by hand-editing one line.
