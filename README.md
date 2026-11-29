# sermount-whisperx-worker

RunPod Serverless worker that tightens Sermount's word timestamps with WhisperX forced
alignment (wav2vec2, `WAV2VEC2_ASR_BASE_960H`). **Timing only.** It never transcribes: the
words come from Sermount's stored whisper-1 transcript and go back out unchanged, in the same
order, each with new start and end times.

RunPod builds this repo from GitHub. Nothing is built or pushed from a laptop unless the
fallback below is needed.

> **Branch `production/transcribe`** also carries the two production transcription images
> (sermount-web `docs/two-pass-transcription-brief.md`, Part W), as new files only. The live
> aligner above is built from `main`; its four files (`Dockerfile`, `handler.py`,
> `requirements.txt`, `download_models.py`) are pinned to main's bytes by
> `tests/test_production_layout.py`. See "Production Parakeet image" at the end.

## Contract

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
- `reason` on failure, one word: `input`, `language` (anything but English in v1),
  `download`, `audio`, `mapping`, `error`.

## Privacy

- The audio is downloaded into a temp dir that is deleted in a `finally`, on success and on
  every failure.
- Logs carry counts and timings only: never words, text, or URLs. WhisperX's own logger
  (which prints segment text on an alignment miss) is silenced, and the RunPod SDK runs at
  `RUNPOD_LOG_LEVEL=INFO` (its default, DEBUG, logs every handler output).
- No network volume. Model weights and NLTK sentence data are baked into the image at build
  time; a worker never downloads anything except the audio it is given.
- RunPod itself keeps a job's input and output for a while after it finishes (the `/status`
  result). The input holds the word list and a signed URL that expires; the output holds no text.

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
python -m pytest -q tests          # handler shape tests; WhisperX, torch and network are faked
```

Before the first release the real aligner ran (no mocks, `--network none`, so nothing was
downloaded at runtime) in a CPU container built from the same `requirements.txt`:

- `test_input.json` clip: 22/22 words scored, one segment, temp dir removed.
- JFK clip repeated 6 times as a 71 s 64 kbps MP3, every word start jittered by up to ±0.5 s,
  one start == end row: 132/132 scored in 3 segments, 0 fallback segments, median start error
  262 ms in, 7 ms out (p95 35 ms, max 77 ms), every `i` preserved, collapsed row re-timed.
  Align time on CPU was 7.3 s for 71 s of audio; GPU is expected to be far faster.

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
  `whisperx==3.8.6 torch==2.8.0 torchaudio==2.8.0 runpod==1.12.0 requests`.
- To change a version, re-resolve the whole lock the same way (in a `python:3.11-slim`
  linux/amd64 container with `pip install --dry-run --report`), never by hand-editing one line.

## Production Parakeet image (branch `production/transcribe`)

Pass one of the two-pass transcription design. Files: `Dockerfile.parakeet`, `handler_parakeet.py`,
`download_models_parakeet.py`, `requirements-parakeet.txt`. RunPod Dockerfile path
`Dockerfile.parakeet`. The trial images it came from are frozen on `feat/transcribe-mode`
(tag `trial-final`).

- **Contract:** `{"mode": "transcribe", "audio_url": "https://...", "language": "en"|"es"}`;
  `engine` may be sent and must be `parakeet-tdt-0.6b-v3`. **Any `options` key is refused**
  (`reason: "options"`), any other key too (`reason: "input"`). Nothing is tunable.
- **Fixed setting** (the bake-off's `parakeet-local-chunk900` row): Parakeet-TDT-0.6B-v3 @ Hub
  `541d1f99c6`, local attention [256, 256] set once per worker, pieces of at most 900 s cut at the
  middle of the quietest 0.3 s inside the last 20 s before each boundary (no overlap, no dropped
  samples), greedy TDT decoding, no phrase boosting. No Canary (6 GB less to pull).
- **Output:** the trial images' transcribe keys plus `detected_language` (always null).
  `engine_id` is `nemo/parakeet-tdt-0.6b-v3@<image_tag>`; the app stores it as provenance.
  `settings` report the pieces (`chunks`, `chunk_cuts`, `empty_chunks`), the per-piece GPU peak
  and memory held, and the model revision.
- **GPU build:** torch **2.12.1+cu129** (CUDA 12.9), compiled for **sm_75 to sm_120**: Turing,
  Ampere, Ada, Hopper and Blackwell; **no V100 or older**. `versions` reports `cuda`, the arch list
  read from torch (`cuda_arch`) and this range. NeMo's own `cu12` extra pins 2.12.0+cu126
  (sm_50..sm_90, crash-loops on Blackwell) and PyTorch publishes no 2.12.x cu128 wheel, so the lock
  is resolved without that extra and pins its other two requirements by hand.
- **Known limit:** Parakeet can drop speech that follows a pause after earlier speech in the same
  input (sermon 6 lost its last 12.6 s; that stretch transcribes on its own). Pass two, the
  reference decoder, restores it; this image does not patch it.
- **Changing the lock:** re-resolve the whole file, never one line: in `python:3.12-slim`
  linux/amd64, `pip install --dry-run --ignore-installed --report report.json
  --extra-index-url https://download.pytorch.org/whl/cu129 "nemo-toolkit[asr]==3.0.0"
  "torch==2.12.1+cu129" "numba-cuda[cu12]" "cuda-python>=12,<13" "runpod==1.12.0" requests`,
  write every `install` entry as `name==version`, and pin torch by its download.pytorch.org URL
  and sha256.
- **Local check:** `python -m pytest -q tests/test_parakeet_handler.py` (NeMo, torch and the
  network faked; the fixture is NeMo's real jfk output), then
  `docker build --platform linux/amd64 -f Dockerfile.parakeet -t sermount-parakeet:local .`
- **Local build record** (2026-11-29, Mac, amd64 emulation): 23.5 min end to end (pip 461 s with
  `pip check` clean, Parakeet bake 152 s with size and sha256 matched, export 517 s, unpack 278 s).
  New layers 11.4 GB (venv 8.93 GB + weights 2.51 GB) against the trial image's 16.9 GB
  (7.98 + 8.87 with Canary). jfk through `handler()` on the built image, CPU, `--network none`:
  22 words, text exact, one piece, `engine_id nemo/parakeet-tdt-0.6b-v3@parakeet-v1.0.0`,
  versions torch 2.12.1+cu129 / CUDA 12.9 / sm_75..sm_120; a job with `options: {}` or
  `{"chunk_secs": 900}` refused with `options`; no transcript word in any log line.
- **Not proven without a GPU:** that the kernels run on an sm_120 card, GPU memory and speed. One
  job on a Blackwell-only pool after the RunPod build answers it.
- **Dependency scan** (`.github/workflows/security-scanning.yml`, this branch): `pip-audit` on
  `requirements-parakeet.txt` (torch read from its URL, which pip-audit would otherwise skip):
  10 findings, all 10 ignored with a written reason each in the workflow; 0 open. None can be
  fixed inside NeMo 3.0.0's bounds: hydra-core<=1.3.2 and lightning<=2.4.0 (NeMo), fsspec<2026.0
  (lightning 2.4.0), setuptools<82 (torch 2.12.1), torch 2.12.x (NeMo's pin).
- **RunPod build:** not yet built (record time and size here after the first build).

## Production decoder image (branch `production/transcribe`)

Pass two of the two-pass transcription design. Files: `Dockerfile.decoder`, `handler_decoder.py`,
`download_models_decoder.py`, `requirements-decoder.txt`. RunPod Dockerfile path `Dockerfile.decoder`.

- **Contract:** `{"mode": "transcribe", "audio_url": "https://...", "language": "en"|"es"}`;
  `engine` may be sent and must be `openai-whisper`. **Any `options` key is refused**
  (`reason: "options"`), any other key too (`reason: "input"`). Nothing is tunable.
- **Fixed setting** (the bake-off's `openai-whisper-v2` row, trial v0.2.3): OpenAI's own decoder,
  openai-whisper 20250625, on the original `large-v2.pt` (URL, size and sha256 pinned), alignment
  heads set explicitly, the package's Python API defaults: greedy at temperature 0 with the 0.2-step
  fallback, `condition_on_previous_text` true, no VAD, word timestamps on. `settings` report every
  default as read from the installed package.
- **Output:** the trial image's transcribe keys plus `detected_language` (always null) and two lists:
  - `stacked`: `[{start, words, min_score}]`, each run of 2+ consecutive words sharing one start
    time that holds 2+ consecutive words scored under 0.4 (sermon 44: exactly 5:59.76 and 9:42.64);
  - `wordless_segments`: `[{start, end}]`, segments whose text has no letter or digit in any script
    (sermon 38: 20, the run of 18 from 30:43 to 31:17 plus 26:35 and 30:24).
  `engine_id` is `openai-whisper/large-v2@<image_tag>`.
- **GPU build:** torch 2.8.0 from PyPI, the CUDA 12.8 build, compiled for **sm_70 to sm_120**
  (Volta to Blackwell). `versions` reports `cuda`, `cuda_arch` and this range.
- **Slim lock:** 130 packages against the trial image's 186: no whisperx, faster-whisper,
  ctranslate2, transformers, nltk, pyannote or av. Every package the decoder runs on (torch, triton,
  numba, llvmlite, numpy, tiktoken, regex, the nvidia-*-cu12 libraries) is the version the bake-off
  measured; regex is pinned to it on purpose. Python 3.11, as in the trial.
- **Changing the lock:** in `python:3.11-slim` linux/amd64, `pip install --dry-run
  --ignore-installed --report report.json "openai-whisper==20250625" "torch==2.8.0"
  "regex==2026.9.29" "runpod==1.12.0" requests`, and write every `install` entry as `name==version`.
- **Local check:** `python -m pytest -q tests/test_decoder_handler.py` (openai-whisper, torch and
  the network faked; fixtures are real decoder output, see the file's docstring), then
  `docker build --platform linux/amd64 -f Dockerfile.decoder -t sermount-decoder:local .`
- **Local build record** (2026-11-29, Mac, amd64 emulation): 22.4 min end to end (pip 479 s with
  `pip check` clean, large-v2.pt bake 109 s with size and sha256 matched, export 453 s, unpack
  283 s). New layers 10.45 GB (venv 7.36 GB + large-v2.pt 3.09 GB) against the trial v0.2.3
  image's 18.4 GB (8.4 + 10.0). jfk through `handler()` on the built image, CPU, `--network none`:
  22 words, words and segment text exact, `stacked` and `wordless_segments` empty, settings read
  from the installed package (beam_size/best_of null, temperature 0.0..1.0, condition true),
  versions torch 2.8.0 / CUDA 12.8 / sm_70..sm_120; a job with `options` refused; no transcript
  word in any log line.
- **Dependency scan** (this branch's workflow): `pip-audit` on `requirements-decoder.txt`: 9 torch
  2.8.0 findings (8 advisories, one listed twice under an alias), all ignored with a written reason
  each; 0 open. Every other package the trial lock carried findings for (filelock, nltk, dnspython,
  opentelemetry-api, transformers, setuptools 84.0.0, av) is not in this lock.
- **RunPod build:** not yet built (record time and size here after the first build).

## Trial Cohere Transcribe image (branch `trial/cohere-transcribe`)

A TRIAL image for the probe of a faster pass two (sermount-web `docs/bake-off-cohere-probe-brief.md`).
Not production. Files: `Dockerfile.cohere`, `handler_cohere.py`, `download_models_cohere.py`,
`requirements-cohere.txt`, `tests/test_cohere_handler.py`, `THIRD_PARTY_MODELS.md`,
`licenses/cohere-transcribe/` (the model card and the Apache 2.0 text). RunPod Dockerfile path `Dockerfile.cohere`. Image tag `cohere-trial-v0.1.0`.

- **Contract:** `{"audio_url": "https://...", "language": "en"}` and nothing else. **Any `options` key is
  refused** (`reason: "options"`) before any download, weight fetch or model load, so a refused job is
  the free tag check; any other key (including `mode` and `engine`) is `reason: "input"`; any language
  but `en` is `reason: "language"`.
- **Model:** `CohereLabs/cohere-transcribe-03-2026` at revision `d552dadc2922ba6f6c1f994f8db904d52dcaf942`
  through transformers 5.24.1's NATIVE `cohere_asr` classes (`trust_remote_code=False`; the repo's own
  `.py` files are never fetched). Licence Apache 2.0, recorded in `THIRD_PARTY_MODELS.md`.
- **Gated weights, fetched at runtime (trial only):** RunPod's GitHub build documents no build secret,
  so the image holds no weights and no token. A worker's first transcribe job downloads the pinned
  files (4.13 GB) with `HF_TOKEN` from the endpoint's environment (set it as a RunPod secret on the
  endpoint, read-only token). Never a build argument, never in a file or a log.
- **Setting (the model as shipped):** the processor's own prompt (punctuation on; it hard-codes no
  inverse text normalisation, so numbers come out as words; no timestamps; no diarization); the hub's
  `generation_config.json` (greedy; it sets no length, so `max_new_tokens` = 256, the model card's value;
  a hub length, if a later pin has one, is used untouched).
- **Long audio:** the feature extractor's own split (35 s pieces, each cut at the quietest 0.1 s in its
  last 5 s, no overlap), fed to `generate()` in batches of `BATCH_SIZE` (16) pieces. Each chunk's
  `start`/`end` (seconds) come from the split's own lengths. A piece whose generation ended without the
  end token is listed in `truncated_chunks`; the bake-off treats any as a failed run.
- **Output:** `transcribed`, `reason`, `engine` (`cohere-transcribe`), `engine_id`, `image_tag`,
  `language`, `detected_language` (null), `text`, `chunks` `[{index, start, end, text}]`, `chunk_count`,
  `truncated_chunks`, `word_count`, `audio_secs`, `download_ms`, `transcribe_ms`, `exec_ms`,
  `peak_gpu_mb`, `gpu_name` (from torch), `settings` (incl. `weights_fetch_ms`, `model_load_ms`) and
  `versions` (incl. `cuda_arch`, torch's compiled list: sm_70 to sm_120, and `cuda_arch_list`).
- **Local check:** `python -m pytest -q tests/test_cohere_handler.py` (torch, transformers and the
  network faked; the model outputs used are real, see the file's docstring; the split-boundary test
  skips without transformers). In the image:
  `docker run --rm -v "$PWD":/repo:ro sermount-cohere:local bash -c 'pip install -q --target /tmp/pt pytest && cd /repo && PYTHONPATH=/tmp/pt python -m pytest -q tests/test_cohere_handler.py'`.
- **Local build record** (2026-11-29, Mac, amd64 emulation): `docker build --platform linux/amd64 -f
  Dockerfile.cohere -t sermount-cohere:local .`: pip 281 s with `pip check` clean, export 444 s; new
  layers 7.3 GB (venv only). jfk through `handler()` on the built image, CPU float32, `--network none`,
  weights from a mounted cache: text exact ("And so, my fellow Americans, ask not what your country can
  do for you, ask what you can do for your country."), 1 chunk, 0 truncated, 76 s transcribe + 97 s
  model load on emulated CPU; `cuda_arch` sm_70..sm_120; a job with `options` refused with no fetch and
  no model load; the checkpoint loads with 0 missing, 0 unexpected, 0 mismatched keys; no transcript
  word in any log line. In-image test file: 30 passed.
- **RunPod build:** not yet built (record time and size here after the first build).
