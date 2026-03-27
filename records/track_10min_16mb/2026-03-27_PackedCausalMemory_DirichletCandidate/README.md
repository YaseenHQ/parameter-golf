# Packed Causal Memory + Dirichlet Candidate

This folder is a working candidate for a record-track submission, not a finished submission.

Current state:

- Starts from the repository baseline `train_gpt.py`, not the accepted 1.1194 stack.
- Adds a build mode that packs static causal n-gram counts from train shards into an artifact.
- Adds an eval path that computes `final_ngram_exact` by mixing neural next-token probabilities with a static causal memory using recursive Dirichlet-style backoff.
- Keeps the neural export path intact, so the script still emits the baseline `final_int8_zlib_roundtrip_exact` reference metric.

## Why this direction

As of March 27, 2026, the live frontier has shifted away from "best neural stack first" and toward static packed causal memory loaded at eval start. The practical implication is that the neural model only needs to be decent and byte-efficient; the main lift is a legal causal memory path.

## Legality model

This candidate is intended to be compliant because:

1. The memory artifact is built from training shards and shipped inside the submission artifact.
2. During eval, each token is scored using only the already-available prefix tokens from the evaluation stream plus the frozen artifact.
3. No future validation tokens are read when scoring the current token.
4. No network calls are required.

## Modes

Build a memory artifact only:

```bash
NGRAM_BUILD_ONLY=1 \
NGRAM_BUILD_OUTPUT=./ngram_artifact.ptz \
NGRAM_ORDERS=1,2,3,4,5,6,7 \
NGRAM_MIN_TOTALS=1,1,2,3,4,4,5 \
NGRAM_BUILD_COMPRESSION=zlib \
NGRAM_BUILD_SHARDS=1 \
NGRAM_BUILD_MAX_TOKENS=1000000 \
python train_gpt.py
```

Train and then evaluate with the memory artifact:

```bash
NGRAM_ENABLED=1 \
NGRAM_ARTIFACT_PATH=./ngram_artifact.ptz \
NGRAM_ORDERS=1,2,3,4,5,6,7 \
NGRAM_MIN_TOTALS=1,1,2,3,4,4,5 \
NGRAM_BACKOFF_MASS=8 \
NGRAM_NEURAL_MASS=16 \
EVAL_STRIDE=64 \
torchrun --standalone --nproc_per_node=8 train_gpt.py
```

## Important limitations

- The artifact builder is intentionally simple and Python-heavy. It is suitable for smoke tests and for defining the artifact format, but it is not yet optimized for full-scale 8B-token builds.
- The Dirichlet mixer is implemented as a first usable baseline, not as a frontier-tuned gating recipe.
- The folder does not yet include real logs or a real `submission.json`.
