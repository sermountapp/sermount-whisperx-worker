# Third-party models

**Rule (set by the owner 2026-11-29, for every open-weight model any image in this repo runs):** before a
model's first image is pushed, add one entry below, and put the model repo's licence file, exactly as
downloaded, under `licenses/<model>/` (if the repo has no licence file, the file that states the licence,
with a `SOURCE.md` saying so). An entry records: model, publisher, repo URL, pinned revision, licence, the
date the weights were first downloaded, and the date access was granted (gated repos only). Change the
entry when the pin changes.

Models already running before this rule (Whisper large-v2, Parakeet TDT 0.6B v3, the aligner's wav2vec2
model) are not yet listed; that backfill is a follow-up on `production/transcribe` and `main`.

## Cohere Transcribe (trial image only)

| Field | Value |
|---|---|
| Model | Cohere Transcribe, `cohere-transcribe-03-2026` (2.07B parameters, BF16) |
| Publisher | Cohere and Cohere Labs |
| Repo | https://huggingface.co/CohereLabs/cohere-transcribe-03-2026 (gated, automatic approval) |
| Pinned revision | `d552dadc2922ba6f6c1f994f8db904d52dcaf942` (head on 2026-11-29). The card's citation names `d96e814882d88c982f39018cbf1d7d930c7722d0`; `model.safetensors` is byte-identical at both (sha256 `987bd3e141c7bfdb5a78f5db11397ee7737308357e6cc0a3f36a4979b158137a`, 4,131,862,976 bytes) |
| Licence | Apache 2.0 (`licenses/cohere-transcribe/`; the repo has no separate licence file) |
| Weights first downloaded | 2026-11-29 (builder, local verification) |
| Access granted | 2026-11-29, on the owner's Hugging Face account |
| Used by | `Dockerfile.cohere` / `handler_cohere.py` (branch `trial/cohere-transcribe`), fetched at runtime |
