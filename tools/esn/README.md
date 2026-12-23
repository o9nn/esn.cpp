# llama.cpp/tools/esn

`llama-esn` trains Echo State Network language models, and runs, adapts and
evaluates them. It is written from first principles in C++11 using only the
standard library: no ggml, BLAS, LAPACK, Python or numpy. `esn.h` holds the
whole implementation. The models it writes run unchanged in llama.cpp, and it
reads the models llama.cpp tools write.

```bash
cmake --build build --target llama-esn

# or on its own, with any C++11 compiler
c++ -std=c++11 -O3 -march=native -pthread tools/esn/esn.cpp -o llama-esn
```

```bash
llama-esn train corpus.txt model.gguf --reservoir-size 1024 --outtype q8_0
llama-esn eval model.gguf held-out.txt
llama-esn generate model.gguf "Once upon a time" -n 200 --temp 0.7
llama-esn learn model.gguf new-text.txt --save adapted.gguf   # predict, then learn, token by token
llama-esn bench model.gguf
llama-esn init untrained.gguf --reservoir-size 2048           # random weights only

llama-cli -m model.gguf -p "Once upon a time" -no-cnv         # the same file in llama.cpp
```

Run it without arguments to list every option.

## Training options

| Option | Default | Meaning |
|--------|---------|---------|
| `--reservoir-size` | 1024 | Reservoir neurons |
| `--embedding-dim` | 512 | Size of the random token embeddings |
| `--spectral-radius` | 0.95 | In (0, 1) |
| `--sparsity` | 0.1 | Fraction of nonzero reservoir weights (`--connectivity`) |
| `--leaking-rate` | 0.3 | In (0, 1] |
| `--input-scaling` | 1 | |
| `--feedback-scaling` | 0 | Feed the emitted token back into the reservoir; 0 = off |
| `--noise-level` | 0 | Noise added to the reservoir while training only |
| `--activation` | tanh | tanh, sigmoid or leaky_relu |
| `--use-bias` | off | Random reservoir bias |
| `--outtype` | f32 | W_res storage: f32, f16, q8_0, q4_0; the readout is trained on it |
| `--no-input-table` | off | Do not store the per-token input drive |
| `--tokenizer` | byte | byte (256 tokens), or none: raw token IDs, any `--vocab-size` |
| `--data-format` | bytes | bytes, u16 or u32 (little-endian token IDs) |
| `--seq-length` | 512 | Tokens per training sequence |
| `--washout` | 0 | Steps per sequence that are not trained on |
| `--n-sequences` | all | |
| `--val-fraction` | 0.1 | Sequences held out to choose lambda and the temperature |
| `--reg-grid` | 0.001,...,1000 | Ridge penalties to choose from (`--lambdas`) |
| `--regularization` | none | One fixed ridge penalty instead |
| `--no-calibrate` | off | Keep raw least-squares outputs as logits |
| `--online` | off | Train sample by sample: `--online-mode rls` or `sgd` |
| `--forgetting-factor`, `--online-reg` | 1, 1e-6 | RLS |
| `--online-lr`, `--weight-decay` | 1e-4, 0 | SGD |
| `--save-online-metadata` | off | Let `llama_esn_update_readout` adapt the model |
| `--adapt-mode`, `--adapt-reg`, `--adapt-lr` | as trained, 1000, 1e-3 | Its update rule, lambda and step |
| `--config`, `--save-config` | | JSON config in and out; later options override a config |
| `--seed`, `--threads` | 42, all cores | The model does not depend on the thread count |

## What is implemented

| Part | Method |
|------|--------|
| Random weights | xoshiro256++ and Box-Muller, so a seed gives the same model with any standard library |
| Spectral radius | Arnoldi iteration (up to 200 steps), then shifted QR on the Hessenberg matrix; exact up to 200 neurons |
| Recurrence | sparse reservoir product, leaky integration, tanh / sigmoid / leaky_relu, optional bias, token feedback, and training noise |
| Storage | F32, F16, Q8_0 and Q4_0, byte for byte as ggml stores them, with half floats written from scratch |
| Arithmetic | every matrix product rounds its vector operand the way ggml's CPU backend does (F16 for F16 matrices, Q8_0 blocks for Q8_0 and Q4_0), so a quantized reservoir is trained on what inference runs |
| Ridge training | streamed `X^T X` and `X^T Y`, blocked Cholesky; the penalty and a softmax temperature are chosen on held-out text, then the readout is refit on all of it |
| Online training | RLS with forgetting, or SGD on cross-entropy; an RLS readout is then temperature-calibrated |
| Runtime | any number of sequences, batched decoding, sequence copy and removal, state save and restore |
| Online adaptation | feedback events and readout updates (ridge, RLS, SGD) with the semantics and return codes of llama.cpp's `llama_esn_*` API |
| Files | GGUF v3 reader and writer; byte tokenizer or raw token IDs |

Training sequences do not overlap and each starts from the zero state, so the
readout also learns the first states of a prompt. A singular system, a
damaged file, or an unsupported tensor type or setting is an error; nothing
falls back to another method.

Trained on 122 kB of this repository's documentation and scored on 11.7 kB of
another file (bits/byte; uniform guessing is 8):

| Reservoir | Bits/byte | Training time (4 cores) |
|-----------|-----------|------|
| 512, tanh, 128-dim embeddings | 5.20 | 6 s |
| 512, sigmoid, 128-dim embeddings | 5.45 | 4 s |
| 1024, tanh | 4.98 | 14 s |
| 2048, tanh | 4.71 | 41 s |

## Agreement with llama.cpp

`tests/test-esn-trainer.cpp` runs the same models in both:

- F32 reservoirs, every activation, with feedback and bias, with or without
  the input table, and with a 300-token vocabulary: logits agree to 1e-4
  (relative) at every step.
- F16, Q8_0 and Q4_0 reservoirs, and files quantized by `llama-quantize`:
  logits agree to 1e-5 over the first steps, and bits per token over 2000
  tokens to 0.02. Rounding the state to Q8_0 or F16 is a step function. A
  one-ulp difference (another `tanh`, another order of summation) that lands
  on a rounding boundary moves a state element by a whole step, and the two
  trajectories part. ggml on two different CPUs behaves the same way.
- Readout adaptation: the same feedback and updates give logits within 2e-6
  of llama.cpp's in ridge, RLS and SGD mode, and the same return codes.

Load models in llama.cpp with `use_extra_bufts = false` (`--no-repack`) for
the closest agreement on quantized files: the repacked CPU kernels round the
vector their own way.

## Learning while reading

`learn` reads a text one token at a time. Each prediction is scored, then the
true token is submitted as feedback, and the readout is updated every
`--every` tokens. A fixed copy of the model reads the same text for
comparison. On 4 kB of documentation the training set never contained (512
neurons):

| Mode | Fixed model | Learning |
|------|------|------|
| SGD, lr 1e-3 (default) | 4.70 | 3.70 |
| ridge, lambda 1000 | 4.70 | 4.43 |
| RLS, lambda 1000 | 4.70 | 4.59 |
| ridge, lambda 1 | 4.70 | 23.3 |

Small lambdas fit the newest samples exactly and overfit, which is why
`--save-online-metadata` stores lambda 1000 and lr 1e-3 unless told
otherwise. `--save` writes the adapted readout into a new model.

## Coming from `scripts/esn_training.py`

The Python trainer was removed; `llama-esn train` replaces it. The options
have the same names, and `--config` reads its JSON configs. What changed:

- `--output model.gguf` and `--train-data file` are positional:
  `llama-esn train file model.gguf`. `--init-only` is `llama-esn init model.gguf`.
- Defaults: sequences of 512 tokens that do not overlap (the script: 128,
  overlapping by half) and no washout (the script: 100).
- The ridge penalty is chosen on held-out text unless `--regularization`
  fixes it; the script used 1e-6 unless `--reg-grid` was given, which made
  sigmoid models worse than uniform (8.33 bits/byte where `llama-esn` gets
  5.45).
- Online training fits the RMS-normalized states that llama.cpp gives the
  readout, and calibrates an RLS readout. The script trained on unnormalized
  states and exported RLS readouts uncalibrated (8.07 bits/byte against 5.60).
- `--save-online-metadata` stores lambda 1000 and lr 1e-3 (`--adapt-reg`,
  `--adapt-lr`) instead of the training values, which made runtime ridge
  updates overfit.
- The same seed draws a different reservoir; models are not bit-identical.

## Not implemented

- An HTTP server and GPU backends: C++11's standard library has no sockets
  or GPU access. Serve the models with `llama-server` instead.
- Quantization types other than F16, Q8_0 and Q4_0 (for example the K-quants
  of `llama-quantize Q4_K_M`); loading such a file is an error.
- Bidirectional and hierarchical reservoirs, which llama.cpp refuses as well.
