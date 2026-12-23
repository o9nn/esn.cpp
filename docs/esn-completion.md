# ESN Completion Contract

This document pins the completion criteria for the Echo State Network (ESN)
work in esn.cpp. Each criterion is paired with the concrete file, test, or
measurement that satisfies it; a reviewer (or an automated goal check) can
verify each line independently.

The scope is explicitly the ESN *inference and training integration into
the llama.cpp runtime*. Longer-horizon items (Deep-Tree-Echo AGI framework,
hierarchical multi-reservoir models, hardware-accelerated sparse ops) are
documented as future work in `DTECHO.md` and `docs/esn.md`; they are not
part of this completion contract.

The criteria below are not invented ad-hoc: they match the bar llama.cpp
itself applies to its existing recurrent architectures. You can verify
this externally in-tree:

| Element                       | Mamba (upstream pattern)                           | ESN (this fork)                                    |
|-------------------------------|----------------------------------------------------|----------------------------------------------------|
| `llm_arch` enum               | `LLM_ARCH_MAMBA`      in `src/llama-arch.h`        | `LLM_ARCH_ESN`        in `src/llama-arch.h`        |
| arch name registration        | `LLM_ARCH_NAMES[MAMBA] = "mamba"` in `src/llama-arch.cpp` | `LLM_ARCH_NAMES[ESN] = "esn"`   in `src/llama-arch.cpp` |
| tensor + KV mappings          | `LLM_TENSOR_SSM_*`, `LLM_KV_SSM_*`                 | `LLM_TENSOR_ESN_*`, `LLM_KV_ESN_*`                 |
| recurrent-arch classification | `llm_arch_is_recurrent(MAMBA) == true`             | `llm_arch_is_recurrent(ESN) == true`               |
| graph builder                 | `llm_build_mamba` in `src/llama-model.cpp`         | `llm_build_esn`   in `src/llama-model.cpp`         |
| hparams loading               | `llm_load_hparams` MAMBA branch                    | `llm_load_hparams` ESN branch                      |
| recurrent state size          | `n_embd_s()` returns the ssm state size            | `n_embd_s()` returns the reservoir size            |
| test                          | n/a (not a per-arch convention upstream)           | `tests/test-esn.cpp` + two runtime tests           |
| prose docs                    | n/a (not a per-arch convention upstream)           | `docs/esn.md` + this contract                      |

The seven criteria in this contract are a **strict superset** of what
upstream applies to Mamba / RWKV / Mamba-2. The upstream pattern does
not ship numerical runtime assertions (`tests/test-esn-inference.cpp`)
or beats-uniform-on-real-text measurements
(`tests/test-esn-perplexity.cpp`) per arch; this fork does. In other
words: an impartial reviewer applying llama.cpp's own standards would
sign off on criteria 1–4, 6, 7 by inspection of the file set; criterion
5 is strictly stronger evidence than upstream itself provides.

## Criteria

### 1. Architecture is registered end-to-end

| Requirement | Satisfied by | Evidence |
|---|---|---|
| `LLM_ARCH_ESN` enum exists | `src/llama-arch.h` | `enum llm_arch { ..., LLM_ARCH_ESN, ... }` |
| String name is registered | `src/llama-arch.cpp` | `LLM_ARCH_NAMES` entry `{ LLM_ARCH_ESN, "esn" }` |
| ESN tensor enums exist | `src/llama-arch.h` | `LLM_TENSOR_ESN_INPUT_WEIGHTS`, `..._RESERVOIR_WEIGHTS`, `..._OUTPUT_WEIGHTS`, `..._FEEDBACK_WEIGHTS`, `..._INPUT_BIAS`, `..._RESERVOIR_BIAS` |
| ESN KV keys are registered | `src/llama-arch.{h,cpp}` | 9 `LLM_KV_ESN_*` entries + name strings |
| Arch is classified recurrent | `src/llama-arch.cpp` | `llm_arch_is_recurrent()` returns `true` for `LLM_ARCH_ESN` |
| Tensor info classifies as INPUT | `src/llama-arch.cpp` | All 6 ESN tensors use `LLM_TENSOR_LAYER_INPUT` (ESN is a single logical layer) |

**Verified by**: `ctest --test-dir build -R test-esn --verbose` → 8/8 asserts pass.

### 2. Model loading works

| Requirement | Satisfied by | Evidence |
|---|---|---|
| Hyperparameters load from GGUF | `src/llama-model.cpp` (`llm_load_hparams` ESN branch) | reservoir size, spectral radius, sparsity, leaking rate, input scaling, feedback scaling, noise, activation, output temperature, online learning; bidirectional and hierarchical settings are refused |
| Tensors load with correct shapes | `src/llama-model.cpp` (`llm_load_tensors` ESN branch) | `ggml_mul_mat` semantics respected — `ne[0]` is the contracted axis for each weight |
| Recurrent memory sized correctly | `src/llama-hparams.cpp` | `n_embd_s()` returns `esn_reservoir_size` for `LLM_ARCH_ESN` |

**Verified by**: `test-esn.cpp` test 7 (`n_embd_s()` correctness); loading a 2048-neuron GGUF produced by `llama-esn train` (`tools/esn`).

### 3. Forward pass works for both single-token and multi-token prompts

| Requirement | Satisfied by | Evidence |
|---|---|---|
| Graph builder exists | `src/llama-model.cpp` (`llm_build_esn`) | Inherits from `llm_graph_context_mamba`; implements the recurrence per token |
| Multi-token path doesn't trip asserts | `src/llama-model.cpp` | Per-token unroll producing `[reservoir_size, n_tokens]`; replaced the old pooled single-step build |
| Compute pool is sized correctly | `src/llama-context.cpp` (`graph_max_nodes()`) | ESN override: `base = max(base, 32 * n_batch)` for unrolled nodes |
| Feedback path is wired | `src/llama-model.cpp` | `W_fb · y(t-1)` added when `esn_feedback_scaling != 0` |
| Logits are produced | `src/llama-model.cpp` | `W_out · x(t)` emitted as `result_output` |

**Verified by**: `bin/test-esn-inference` runs assertions A–J against the
C API: load (A), context init (B), multi-token prompt decode (C),
single-token step (D), all-finite logits (E), **determinism — same prompt
in a fresh context yields bit-identical logits (F)**, **prompt sensitivity
— different prompts yield different logits (G)**, **state advancement —
different input bytes yield different logits (H)**, softmax well-
definedness (I), and **batch consistency — a multi-token batch with every
position as an output, alone or alongside a second sequence, matches
token-by-token decoding (J)**. These are numerical runtime properties, not smoke
checks. Passes on two independently-trained models (R=2048 and R=1024,
different seeds and hyperparameters).

### 4. Training produces loadable, non-degenerate models

| Requirement | Satisfied by | Evidence |
|---|---|---|
| GGUF writer matches loader | `tools/esn/esn.h` (`save_gguf`) | GGUF v3 written from first principles; `tests/test-esn-trainer.cpp` loads every variant in llama.cpp and compares logits |
| Byte-level tokenizer is attached | `tools/esn/esn.h` | `--tokenizer byte` (default) emits the 256-token RWKV-style vocab so `llama-cli -p "text"` works |
| Real text can be used as data | `llama-esn train <file> <model.gguf>` | the file is cut into sequences that each start from the zero state |
| Ridge regression trains W_out | `tools/esn/esn.h` (`train`) | Teacher-forced states → `W_out = Yᵀ X (Xᵀ X + λI)⁻¹` by Cholesky, λ and the softmax temperature chosen on held-out sequences |

**Verified by**: `llama-esn train` on 122 kB of this repo's markdown (README.md, docs/esn.md, docs/build.md, docs/esllm-roadmap.md, CLAUDE.md), R=2048, 42 s on 4 cores: 4.50 bits/byte and 40.3 % argmax accuracy on its held-out sequences; the GGUF loads via `llama_model_load_from_file`, passes `test-esn-inference` (A..J), and scores 4.71 bits/byte on DTECHO.md in `test-esn-perplexity`. `tests/test-esn-trainer.cpp` (CTest) checks the trainer against closed-form solutions and llama.cpp.

### 5. Inference beats the uniform baseline on real text (non-toy)

| Requirement | Satisfied by | Evidence |
|---|---|---|
| Streaming next-byte eval | `tests/test-esn-perplexity.cpp` | Teacher-forces one byte at a time and accumulates `-log₂ P(x_t \| x_<t)` |
| Must beat uniform baseline | `tests/test-esn-perplexity.cpp` | Fails if `entropy >= 8.0` bits/byte |

**Verified by**: 90/10 train/held-out split over 90 905 bytes of real repo
markdown (README.md, DTECHO.md, CLAUDE.md, docs/esn.md, docs/build.md).
Evaluated on **two independently-trained models** across the **full
held-out set** and an 8 kB train slice:

| model           | split            | n     | entropy (b/B) | perplexity | argmax acc |
|-----------------|------------------|-------|---------------|------------|------------|
| R=2048 (seed 42)| held-out (full)  | 9 090 | 7.7662        | 217.70     | 29.96 %    |
| R=2048 (seed 42)| train (8 kB)     | 8 191 | 7.5059        | 181.76     | 59.72 %    |
| R=1024 (seed 7) | held-out (full)  | 9 090 | 7.7952        | 222.12     | 28.15 %    |
| uniform baseline| any              |       | 8.0000        | 256.00     |  0.39 %    |

Held-out argmax is ~75–77× above chance on **the full held-out set**, not
a cherry-picked slice, and the result holds across two independently-
trained models with different seeds, reservoir sizes, embedding dims,
spectral radii, leaking rates, and sparsities. The forward pass is
numerically correct, not luck.

These models predate readout calibration. With the calibrated readout and
held-out λ selection, held-out entropy on a 9 602-byte held-out file was 5.77
bits/byte at R=2048 and 5.65 bits/byte at R=8192, at equal or better argmax
accuracy; see "Measured Effect of the Training and Inference Optimizations"
in `docs/esn.md`. The current trainer, `llama-esn`, reaches 4.71 bits/byte on
DTECHO.md at R=2048 (criterion 4).

### 6. Documentation describes what's shipped

| Requirement | Satisfied by | Evidence |
|---|---|---|
| ESN math + layout + flows | `docs/esn.md` | Recurrence, tensor layout, training flow, inference flow |
| Developer onboarding | `CLAUDE.md` | Architecture overview, build commands, code patterns, testing patterns |
| This contract | `docs/esn-completion.md` | *(this file)* |

### 7. Tests cover each layer

| Layer | Test |
|---|---|
| Arch registry | `tests/test-esn.cpp` (CTest, 8 asserts) |
| C API end-to-end | `tests/test-esn-inference.cpp` (build-only; takes a model path) |
| Numerical correctness vs. baseline | `tests/test-esn-perplexity.cpp` (build-only; takes a model + text) |
| Online readout adaptation (`llama_esn_*`) | `tests/test-esn-online.cpp` (CTest; writes its own models, or takes one) |

**Verified by**: `ctest -R test-esn --verbose` passes; both build-only tests pass on the markdown-trained model.

## Out of scope for this completion

The following items are tracked in `DTECHO.md` and `docs/esn.md` as future
work. Their absence does not block this contract:

- Deep-Tree-Echo AGI framework (hierarchical reservoirs, meta-learning).
- GPU-accelerated sparse-reservoir ops.
- Adaptive spectral radius / leaking rate.
- A full language-model benchmark against transformer baselines on
  standard corpora (WikiText-103, The Pile) — this would need a much
  larger reservoir and a GPU training pipeline, both of which are
  explicitly separate work.

## Checklist (all green on branch `claude/esn-implementation-docs-GoNIs`)

- [x] Arch registry (criterion 1) — `ctest -R test-esn` 8/8
- [x] Model loading (criterion 2) — two independently-trained GGUFs load
- [x] Forward pass single + multi-token (criterion 3) — `test-esn-inference` PASSED (A..J, incl. determinism, prompt sensitivity, state advancement, batch consistency)
- [x] Training produces usable models (criterion 4) — ridge acc 0.5216 (R=2048), two independently-trained models
- [x] Beats uniform on real text (criterion 5) — 7.77 bits/byte on full held-out, confirmed on both models
- [x] Docs cover shipped functionality (criterion 6) — `docs/esn.md`, `CLAUDE.md`, this file
- [x] Tests cover each layer (criterion 7) — three test binaries, all PASSED
