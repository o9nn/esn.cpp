# llama.cpp/examples/esn-scratch

Echo State Network language models from first principles, in C++11 using
only the standard library: no ggml, BLAS, LAPACK, Python or numpy.
`esn-scratch.h` covers training, inference, online adaptation, evaluation and
GGUF I/O. The models it writes run unchanged in llama.cpp, and it reads the
models llama.cpp tools write.

```bash
# on its own
c++ -std=c++11 -O3 -march=native -pthread examples/esn-scratch/esn-scratch.cpp -o esn-scratch

# or with the rest of the project
cmake --build build --target llama-esn-scratch
```

```bash
./esn-scratch train corpus.txt model.gguf --reservoir-size 1024 --outtype q8_0
./esn-scratch eval model.gguf held-out.txt
./esn-scratch generate model.gguf "Once upon a time" -n 200 --temp 0.7
./esn-scratch learn model.gguf new-text.txt --save adapted.gguf   # predict, then learn, token by token
./esn-scratch bench model.gguf

llama-cli -m model.gguf -p "Once upon a time" -no-cnv            # the same file in llama.cpp
```

Run it without arguments to list every option. The model options use the
names of `scripts/esn_training.py`, and `--config` reads that script's JSON
configs (later options override them).

## What is implemented

| Part | Method |
|------|--------|
| Random weights | xoshiro256++ and Box-Muller, so a seed gives the same model with any standard library |
| Spectral radius | Arnoldi iteration (up to 200 steps), then shifted QR on the Hessenberg matrix; exact up to 200 neurons |
| Recurrence | sparse reservoir product, leaky integration, tanh / sigmoid / leaky_relu, optional bias, token feedback, and training noise |
| Storage | F32, F16, Q8_0 and Q4_0, byte for byte as ggml stores them, with half floats written from scratch |
| Arithmetic | every matrix product rounds its vector operand the way ggml's CPU backend does (F16 for F16 matrices, Q8_0 blocks for Q8_0 and Q4_0), so a quantized reservoir is trained on what inference runs |
| Ridge training | streamed `X^T X` and `X^T Y`, blocked Cholesky; penalty and temperature chosen on held-out text, then refit on all of it |
| Online training | RLS with forgetting, or SGD on cross-entropy; an RLS readout is then temperature-calibrated |
| Runtime | any number of sequences, batched decoding, sequence copy and removal, state save and restore |
| Online adaptation | feedback events and readout updates (ridge, RLS, SGD) with the semantics and return codes of llama.cpp's `llama_esn_*` API |
| Files | GGUF v3 reader and writer; byte tokenizer or raw token IDs (`--tokenizer none`, any vocabulary size, `--data-format u16/u32`) |

Results do not depend on `--threads`. A singular system, a damaged file, an
unsupported tensor type or setting is an error; nothing falls back to another
method.

## Agreement with llama.cpp

`tests/test-esn-scratch.cpp` runs the same models in both:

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

Small lambdas fit the newest samples exactly and overfit. That is why
`--save-online-metadata` stores lambda 1000 and lr 1e-3 by default
(`--adapt-reg`, `--adapt-lr`, `--adapt-mode`), rather than the training
values. `--save` writes the adapted readout into a new model.

## Differences from `scripts/esn_training.py`

- Sequences do not overlap and start from the zero state, and there is no
  washout by default, so the readout is also trained on the first states of a
  prompt.
- The ridge penalty is selected on held-out text unless `--regularization`
  fixes it. The script uses 1e-6 unless `--reg-grid` is given, which is too
  small for sigmoid reservoirs.
- Online training fits the RMS-normalized states llama.cpp gives the readout,
  and calibrates an RLS readout. The script trains on unnormalized states and
  exports RLS readouts uncalibrated.

Trained on 122 kB of this repository's documentation and scored on 11.7 kB of
another file (bits/byte, lower is better; uniform guessing is 8):

| Model | `esn_training.py` defaults | `esn-scratch` defaults |
|-------|------|------|
| 512 neurons, tanh, 128-dim embeddings | 5.24 | 5.20 |
| 512 neurons, sigmoid, 128-dim embeddings | 8.33 | 5.45 |
| 1024 neurons, tanh | 5.17 | 4.98 |

Training the 1024-neuron model takes 14 s on 4 cores, against 8 s for the
script, whose numpy calls an optimized BLAS.

## Not implemented

- An HTTP server and GPU backends: C++11's standard library has no sockets
  or GPU access. Serve the models with `llama-server` instead.
- Quantization types other than F16, Q8_0 and Q4_0 (for example the K-quants
  of `llama-quantize Q4_K_M`); loading such a file is an error.
- Bidirectional and hierarchical reservoirs, which llama.cpp refuses as well.
