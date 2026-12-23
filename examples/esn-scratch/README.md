# llama.cpp/examples/esn-scratch

An Echo State Network language model from first principles: training,
inference, evaluation and GGUF I/O in C++11, using only the standard library.
No ggml, BLAS, LAPACK, Python or numpy.

```bash
# on its own
c++ -std=c++11 -O3 -march=native -pthread examples/esn-scratch/esn-scratch.cpp -o esn-scratch

# or with the rest of the project
cmake --build build --target llama-esn-scratch
```

```bash
./esn-scratch train corpus.txt model.gguf --reservoir-size 1024
./esn-scratch eval model.gguf held-out.txt
./esn-scratch generate model.gguf "Once upon a time" -n 200 --temp 0.7

# the same file runs in llama.cpp
llama-cli -m model.gguf -p "Once upon a time" -no-cnv
```

Run it without arguments for all options. `esn-scratch.h` is the whole
implementation and can be included on its own.

## What is implemented

| Step | Method |
|------|--------|
| Random weights | xoshiro256++ and Box-Muller, so a seed does not depend on the standard library's distributions |
| Spectral radius | Arnoldi iteration (up to 200 steps), then shifted QR on the Hessenberg matrix; exact to rounding up to 200 neurons |
| Recurrence | sparse (CSR) reservoir product, leaky integration, tanh / sigmoid / leaky_relu, optional bias and token feedback |
| Readout | ridge regression: streamed `X^T X` and `X^T Y`, blocked Cholesky |
| Penalty and temperature | chosen on held-out text, then the readout is refit on all of it |
| Model file | GGUF v3 writer and reader (F32 tensors) |

The trained model does not depend on `--threads`. A singular system, a
damaged file or an unsupported model is an error; nothing falls back to
another method.

## Differences from `scripts/esn_training.py`

- Sequences do not overlap, start from the zero state and have no washout, so
  the readout is trained on the first states of a prompt too.
- The ridge penalty is always selected on held-out text. The Python script
  uses 1e-6 unless `--reg-grid` is given, which is too small for sigmoid
  reservoirs.
- It stores W_res as F32 only, and has no online training. Use the script for
  F16 or quantized reservoirs. `--online` marks the model as adaptable with
  `llama_esn_update_readout`.

Trained on 122 kB of this repository's documentation and scored on 11.7 kB of
another file (bits/byte, lower is better; uniform guessing is 8):

| Model | `esn_training.py` defaults | `esn-scratch` defaults |
|-------|------|------|
| 512 neurons, tanh, 128-dim embeddings | 5.24 | 5.20 |
| 512 neurons, sigmoid, 128-dim embeddings | 8.33 | 5.45 |
| 1024 neurons, tanh | 5.17 | 4.98 |

Training the 1024-neuron model took 14 s on 4 cores, against 8 s for the
script, whose numpy calls an optimized BLAS.

`tests/test-esn-scratch.cpp` checks the numerics against known answers and the
logits against llama.cpp's ESN graph.
