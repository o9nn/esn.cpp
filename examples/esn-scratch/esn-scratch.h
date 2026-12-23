// An Echo State Network from first principles: C++11 standard library only.
//
// Everything needed to go from a text file to a language model that llama.cpp
// loads is in this header: random numbers, the spectral radius of the
// reservoir (Arnoldi iteration + shifted QR), the sparse recurrence, ridge
// regression (normal equations + Cholesky), logit calibration, and GGUF
// reading and writing. It uses no ggml, BLAS, LAPACK or Python.
//
//   x(t) = (1 - a) x(t-1) + a f(W_res x(t-1) + d[token(t)])
//   z(t) = W_out x(t) / rms(x(t))
//
// d[token] is everything the pre-activation gets from the input token:
//   d[k] = s_in W_in e_k + b_in + b_res + s_fb W_fb[k]
// Only W_out is trained. This is the recurrence of llm_build_esn in
// src/llama-model.cpp; tests/test-esn-scratch.cpp checks that the two agree.

#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace esn_scratch {

constexpr int   N_VOCAB = 256;    // one token per byte
constexpr float RMS_EPS = 1e-6f;  // esn.attention.layernorm_rms_eps

//
// parallel loop
//

// Calls fn(i) for i in [0, n) on n_threads threads. Every use below writes
// disjoint data per i, so results do not depend on n_threads.
template <typename F>
void parallel_for(size_t n, int n_threads, const F & fn) {
    const size_t n_workers = std::min<size_t>(n, (size_t) std::max(1, n_threads));
    std::atomic<size_t> next{0};
    auto work = [&]() {
        for (size_t i = next++; i < n; i = next++) {
            fn(i);
        }
    };
    std::vector<std::thread> workers;
    for (size_t t = 1; t < n_workers; ++t) {
        workers.emplace_back(work);
    }
    work();
    for (auto & w : workers) {
        w.join();
    }
}

//
// random numbers
//

// xoshiro256++ seeded by splitmix64. The distributions of <random> differ
// between standard libraries; this gives one sequence per seed everywhere.
struct rng {
    uint64_t s[4];

    explicit rng(uint64_t seed) {
        for (auto & v : s) {
            seed += 0x9e3779b97f4a7c15ull;
            uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
            v = z ^ (z >> 31);
        }
    }

    static uint64_t rotl(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    uint64_t next() {
        const uint64_t result = rotl(s[0] + s[3], 23) + s[0];
        const uint64_t t      = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    // [0, 1)
    double uniform() {
        return (double) (next() >> 11) / 9007199254740992.0 /* 2^53 */;
    }

    // N(0, 1), Box-Muller
    double normal() {
        const double r = std::sqrt(-2.0 * std::log(1.0 - uniform()));
        return r * std::cos(6.283185307179586 * uniform());
    }
};

//
// linear algebra
//

// Independent partial sums let the compiler vectorize without -ffast-math.
template <typename T>
T dot(const T * a, const T * b, size_t n) {
    constexpr size_t L = 16;
    T lane[L] = {};
    size_t i = 0;
    for (; i + L <= n; i += L) {
        for (size_t l = 0; l < L; ++l) {
            lane[l] += a[i + l] * b[i + l];
        }
    }
    T sum = 0;
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    for (size_t l = 0; l < L; ++l) {
        sum += lane[l];
    }
    return sum;
}

// Square matrix in compressed sparse row form. At 10% connectivity a step
// costs a tenth of the dense product.
struct sparse_matrix {
    std::vector<size_t>  row_begin; // [n + 1]
    std::vector<int32_t> col;
    std::vector<float>   val;

    size_t n() const { return row_begin.empty() ? 0 : row_begin.size() - 1; }

    template <typename T>
    T row_dot(size_t r, const T * x) const {
        T     s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        size_t k = row_begin[r];
        const size_t end = row_begin[r + 1];
        for (; k + 4 <= end; k += 4) {
            s0 += (T) val[k + 0] * x[col[k + 0]];
            s1 += (T) val[k + 1] * x[col[k + 1]];
            s2 += (T) val[k + 2] * x[col[k + 2]];
            s3 += (T) val[k + 3] * x[col[k + 3]];
        }
        for (; k < end; ++k) {
            s0 += (T) val[k] * x[col[k]];
        }
        return (s0 + s1) + (s2 + s3);
    }
};

// Largest eigenvalue modulus of an upper Hessenberg matrix H (m x m, row
// major): QR iteration with Wilkinson shifts, deflating from the bottom.
inline double hessenberg_radius(const std::vector<double> & H_in, size_t m) {
    using cplx = std::complex<double>;
    std::vector<cplx> H(H_in.begin(), H_in.end());
    auto at = [&](size_t i, size_t j) -> cplx & { return H[i * m + j]; };

    const double eps = std::numeric_limits<double>::epsilon();
    double radius = 0.0;
    size_t hi     = m; // the active block ends at row hi - 1
    int    iter   = 0;
    while (hi > 0) {
        // the active block starts below the last negligible subdiagonal
        size_t lo = hi - 1;
        while (lo > 0) {
            const double scale = std::abs(at(lo - 1, lo - 1)) + std::abs(at(lo, lo));
            if (std::abs(at(lo, lo - 1)) <= eps * (scale > 0.0 ? scale : 1.0)) {
                break;
            }
            --lo;
        }
        if (lo == hi - 1) {
            radius = std::max(radius, std::abs(at(hi - 1, hi - 1)));
            --hi;
            iter = 0;
            continue;
        }
        if (++iter > 300) {
            throw std::runtime_error("spectral radius: QR iteration did not converge");
        }

        // shift: the eigenvalue of the trailing 2x2 block nearest its corner
        const cplx a = at(hi - 2, hi - 2), b = at(hi - 2, hi - 1);
        const cplx c = at(hi - 1, hi - 2), d = at(hi - 1, hi - 1);
        const cplx half = 0.5 * (a + d);
        const cplx root = std::sqrt(0.25 * (a - d) * (a - d) + b * c);
        cplx shift = std::abs(half + root - d) < std::abs(half - root - d) ? half + root : half - root;
        if (iter % 11 == 10) {
            shift = std::abs(c) + std::abs(d); // breaks a cycle
        }

        // H - shift I = Q R with Givens rotations, then H = R Q + shift I
        std::vector<std::pair<cplx, cplx>> rot(hi - lo - 1);
        for (size_t i = lo; i < hi; ++i) {
            at(i, i) -= shift;
        }
        for (size_t k = lo; k + 1 < hi; ++k) {
            const cplx   p = at(k, k), q = at(k + 1, k);
            const double r = std::sqrt(std::norm(p) + std::norm(q));
            const cplx  cs = r > 0.0 ? p / r : cplx(1.0);
            const cplx  sn = r > 0.0 ? q / r : cplx(0.0);
            rot[k - lo] = { cs, sn };
            for (size_t j = k; j < hi; ++j) {
                const cplx u = at(k, j), v = at(k + 1, j);
                at(k,     j) = std::conj(cs) * u + std::conj(sn) * v;
                at(k + 1, j) = cs * v - sn * u;
            }
        }
        for (size_t k = lo; k + 1 < hi; ++k) {
            const cplx cs = rot[k - lo].first, sn = rot[k - lo].second;
            for (size_t i = lo; i <= std::min(k + 1, hi - 1); ++i) {
                const cplx u = at(i, k), v = at(i, k + 1);
                at(i, k)     = u * cs + v * sn;
                at(i, k + 1) = v * std::conj(cs) - u * std::conj(sn);
            }
        }
        for (size_t i = lo; i < hi; ++i) {
            at(i, i) += shift;
        }
    }
    return radius;
}

// Spectral radius of W from the Ritz values of a Krylov subspace. Exact (to
// rounding) when krylov_dim reaches n; the outermost eigenvalues, the ones
// that matter here, converge first otherwise.
inline double spectral_radius(const sparse_matrix & W, int n_threads, size_t krylov_dim = 200) {
    const size_t n = W.n();
    size_t       m = std::min(krylov_dim, n);
    std::vector<std::vector<double>> Q(1, std::vector<double>(n));
    std::vector<double> H(m * m, 0.0);

    rng gen(1);
    for (auto & q : Q[0]) {
        q = gen.normal();
    }
    const double norm0 = std::sqrt(dot(Q[0].data(), Q[0].data(), n));
    for (auto & q : Q[0]) {
        q /= norm0;
    }

    for (size_t j = 0; j < m; ++j) {
        std::vector<double> v(n);
        const size_t chunk = 64;
        parallel_for((n + chunk - 1) / chunk, n_threads, [&](size_t c) {
            for (size_t r = c * chunk; r < std::min(n, (c + 1) * chunk); ++r) {
                v[r] = W.row_dot(r, Q[j].data());
            }
        });
        const double before = std::sqrt(dot(v.data(), v.data(), n));
        for (int pass = 0; pass < 2; ++pass) { // Gram-Schmidt, twice for stability
            for (size_t i = 0; i <= j; ++i) {
                const double h = dot(Q[i].data(), v.data(), n);
                H[i * m + j] += h;
                for (size_t r = 0; r < n; ++r) {
                    v[r] -= h * Q[i][r];
                }
            }
        }
        if (j + 1 == m) {
            break;
        }
        const double norm = std::sqrt(dot(v.data(), v.data(), n));
        if (norm <= 1e-12 * before) { // the subspace is invariant: H is complete
            std::vector<double> sub((j + 1) * (j + 1));
            for (size_t r = 0; r <= j; ++r) {
                std::copy_n(&H[r * m], j + 1, &sub[r * (j + 1)]);
            }
            H = std::move(sub);
            m = j + 1;
            break;
        }
        H[(j + 1) * m + j] = norm;
        for (auto & x : v) {
            x /= norm;
        }
        Q.push_back(std::move(v));
    }
    return hessenberg_radius(H, m);
}

// In-place Cholesky A = L L^T of a symmetric n x n matrix given by its lower
// triangle (row major). Returns false when a pivot is not safely positive.
inline bool cholesky(std::vector<double> & A, size_t n, int n_threads) {
    constexpr size_t NB = 64;
    double max_diag = 0.0;
    for (size_t i = 0; i < n; ++i) {
        max_diag = std::max(max_diag, A[i * n + i]);
    }
    const double tiny = max_diag * (double) n * std::numeric_limits<double>::epsilon();

    for (size_t k0 = 0; k0 < n; k0 += NB) {
        const size_t k1 = std::min(n, k0 + NB);
        // subtract the contribution of the finished columns [0, k0)
        parallel_for(n - k0, n_threads, [&](size_t r) {
            const size_t i = k0 + r;
            for (size_t j = k0; j < std::min(k1, i + 1); ++j) {
                A[i * n + j] -= dot(&A[i * n], &A[j * n], k0);
            }
        });
        for (size_t j = k0; j < k1; ++j) {
            const double d = A[j * n + j] - dot(&A[j * n + k0], &A[j * n + k0], j - k0);
            if (!(d > tiny)) {
                return false;
            }
            A[j * n + j] = std::sqrt(d);
            for (size_t i = j + 1; i < k1; ++i) {
                A[i * n + j] = (A[i * n + j] - dot(&A[i * n + k0], &A[j * n + k0], j - k0)) / A[j * n + j];
            }
        }
        parallel_for(n - k1, n_threads, [&](size_t r) {
            const size_t i = k1 + r;
            for (size_t j = k0; j < k1; ++j) {
                A[i * n + j] = (A[i * n + j] - dot(&A[i * n + k0], &A[j * n + k0], j - k0)) / A[j * n + j];
            }
        });
    }
    return true;
}

// Normal equations of the readout: least squares needs only these sums.
struct normal_equations {
    size_t              n_res  = 0;
    size_t              n_rows = 0;
    std::vector<double> xtx; // [n_res, n_res], lower triangle
    std::vector<double> xty; // [N_VOCAB, n_res]: y is one-hot, so row k sums the x with target k

    explicit normal_equations(size_t n) : n_res(n), xtx(n * n, 0.0), xty(N_VOCAB * n, 0.0) {}

    void add(const normal_equations & o) {
        n_rows += o.n_rows;
        for (size_t i = 0; i < xtx.size(); ++i) { xtx[i] += o.xtx[i]; }
        for (size_t i = 0; i < xty.size(); ++i) { xty[i] += o.xty[i]; }
    }

    // X: [n, n_res] features, y: [n] targets
    void accumulate(const std::vector<float> & X, const std::vector<uint8_t> & y, int n_threads) {
        const size_t n = y.size();
        // one row per feature, so x_i . x_j over the samples is contiguous
        std::vector<float> F(n_res * n);
        for (size_t t = 0; t < n; ++t) {
            for (size_t i = 0; i < n_res; ++i) {
                F[i * n + t] = X[t * n_res + i];
            }
            double * sum = &xty[y[t] * n_res];
            for (size_t i = 0; i < n_res; ++i) {
                sum[i] += X[t * n_res + i];
            }
        }
        constexpr size_t TILE = 32;
        const size_t n_tiles = (n_res + TILE - 1) / TILE;
        parallel_for(n_tiles, n_threads, [&](size_t rev) {
            const size_t ti = n_tiles - 1 - rev; // longest rows first
            for (size_t tj = 0; tj <= ti; ++tj) {
                for (size_t i = ti * TILE; i < std::min(n_res, (ti + 1) * TILE); ++i) {
                    for (size_t j = tj * TILE; j < std::min(i + 1, (tj + 1) * TILE); ++j) {
                        xtx[i * n_res + j] += dot(&F[i * n], &F[j * n], n);
                    }
                }
            }
        });
        n_rows += n;
    }

    // W = Y^T X (X^T X + lambda I)^-1, [N_VOCAB, n_res]; false if singular
    bool solve(double lambda, int n_threads, std::vector<float> & W) const {
        const size_t n = n_res;
        std::vector<double> L = xtx;
        for (size_t i = 0; i < n; ++i) {
            L[i * n + i] += lambda;
        }
        if (!cholesky(L, n, n_threads)) {
            return false;
        }
        W.assign(N_VOCAB * n, 0.0f);
        parallel_for(N_VOCAB, n_threads, [&](size_t k) {
            std::vector<double> b(&xty[k * n], &xty[k * n] + n);
            for (size_t i = 0; i < n; ++i) { // L u = b
                b[i] = (b[i] - dot(&L[i * n], b.data(), i)) / L[i * n + i];
            }
            for (size_t i = n; i-- > 0;) {   // L^T w = u
                b[i] /= L[i * n + i];
                for (size_t j = 0; j < i; ++j) {
                    b[j] -= b[i] * L[i * n + j];
                }
            }
            for (size_t i = 0; i < n; ++i) {
                W[k * n + i] = (float) b[i];
            }
        });
        return true;
    }
};

//
// the network
//

enum activation : uint32_t { TANH = 0, SIGMOID = 1, LEAKY_RELU = 2 };

struct config {
    uint32_t n_res            = 1024;
    uint32_t n_embd           = 512;
    uint32_t n_ctx            = 2048;
    float    spectral_radius  = 0.95f;
    float    connectivity     = 0.1f;  // fraction of nonzero W_res entries
    float    leaking_rate     = 0.3f;
    float    input_scaling    = 1.0f;
    float    feedback_scaling = 0.0f;  // 0: no W_fb
    uint32_t act              = TANH;
    bool     use_bias         = false;

    // the limits llama_hparams::validate_esn_params enforces at load
    void validate() const {
        auto need = [](bool ok, const char * msg) {
            if (!ok) {
                throw std::invalid_argument(msg);
            }
        };
        need(n_res  > 0 && n_res  <= (1u << 20), "reservoir size must be in [1, 2^20]");
        need(n_embd > 0 && n_embd <= (1u << 20), "embedding size must be in [1, 2^20]");
        need(n_ctx  > 0,                         "context length must be > 0");
        need(spectral_radius > 0.0f && spectral_radius < 1.0f,  "spectral radius must be in (0, 1)");
        need(connectivity    > 0.0f && connectivity   <= 1.0f,  "connectivity must be in (0, 1]");
        need(leaking_rate    > 0.0f && leaking_rate   <= 1.0f,  "leaking rate must be in (0, 1]");
        need(input_scaling   > 0.0f && std::isfinite(input_scaling),     "input scaling must be > 0");
        need(feedback_scaling >= 0.0f && std::isfinite(feedback_scaling), "feedback scaling must be >= 0");
        need(act <= LEAKY_RELU, "unknown activation");
    }
};

struct model {
    config             cfg;
    std::vector<float> tok_embd;      // [N_VOCAB, n_embd]
    std::vector<float> w_in;          // [n_res, n_embd]
    sparse_matrix      w_res;         // [n_res, n_res]
    std::vector<float> w_fb;          // [N_VOCAB, n_res], or empty
    std::vector<float> b_in, b_res;   // [n_res], or empty
    std::vector<float> norm;          // [n_res], all ones when trained here
    std::vector<float> w_out;         // [N_VOCAB, n_res], temperature included
    std::vector<float> drive;         // [N_VOCAB, n_res]
    float              temperature = 0.0f; // scale of the one-hot targets W_out is fit to

    // Draws every fixed weight and rescales W_res to cfg.spectral_radius.
    // Returns the radius before rescaling.
    double init(uint64_t seed, int n_threads) {
        cfg.validate();
        const size_t R = cfg.n_res, E = cfg.n_embd;
        rng gen(seed);
        auto fill = [&](std::vector<float> & v, size_t n, double scale) {
            v.resize(n);
            for (auto & x : v) {
                x = (float) (gen.normal() * scale);
            }
        };
        fill(tok_embd, N_VOCAB * E, 0.02);
        fill(w_in, R * E, 1.0);
        w_res = {};
        w_res.row_begin.push_back(0);
        for (size_t r = 0; r < R; ++r) {
            for (size_t c = 0; c < R; ++c) {
                if (gen.uniform() < cfg.connectivity) {
                    w_res.col.push_back((int32_t) c);
                    w_res.val.push_back((float) gen.normal());
                }
            }
            w_res.row_begin.push_back(w_res.col.size());
        }
        w_fb.clear();
        b_in.clear();
        b_res.clear();
        if (cfg.feedback_scaling > 0.0f) {
            fill(w_fb, N_VOCAB * R, 1.0);
        }
        if (cfg.use_bias) {
            b_in.assign(R, 0.0f);
            fill(b_res, R, 0.1);
        }
        norm.assign(R, 1.0f);
        w_out.clear();
        temperature = 0.0f;

        const double radius = esn_scratch::spectral_radius(w_res, n_threads);
        // a (nearly) nilpotent W_res has no radius to rescale
        if (!(radius > 1e-6)) {
            throw std::runtime_error("the reservoir has spectral radius 0: "
                                     "raise the connectivity or the reservoir size, or change the seed");
        }
        for (auto & v : w_res.val) {
            v = (float) (v * cfg.spectral_radius / radius);
        }
        build_drive();
        return radius;
    }

    void build_drive() {
        const size_t R = cfg.n_res, E = cfg.n_embd;
        drive.assign(N_VOCAB * R, 0.0f);
        for (size_t k = 0; k < N_VOCAB; ++k) {
            for (size_t i = 0; i < R; ++i) {
                float d = dot(&w_in[i * E], &tok_embd[k * E], E) * cfg.input_scaling;
                if (!b_in.empty())  { d += b_in[i]; }
                if (!b_res.empty()) { d += b_res[i]; }
                if (!w_fb.empty())  { d += cfg.feedback_scaling * w_fb[k * R + i]; }
                drive[k * R + i] = d;
            }
        }
    }

    // One step of the recurrence: x <- (1 - a) x + a f(W_res x + d[token])
    void step(std::vector<float> & x, std::vector<float> & scratch, uint8_t token) const {
        const size_t  R = cfg.n_res;
        const float   a = cfg.leaking_rate;
        const float * d = &drive[token * R];
        for (size_t i = 0; i < R; ++i) {
            const float p = w_res.row_dot(i, x.data()) + d[i];
            float f;
            switch (cfg.act) {
                case SIGMOID:    f = 1.0f / (1.0f + std::exp(-p));  break;
                case LEAKY_RELU: f = p > 0.0f ? p : 0.01f * p;      break;
                default:         f = std::tanh(p);                  break;
            }
            scratch[i] = (1.0f - a) * x[i] + a * f;
        }
        x.swap(scratch);
    }

    // What W_out reads: the state scaled to unit root mean square.
    void features(const std::vector<float> & x, float * out) const {
        const size_t R     = cfg.n_res;
        const float  scale = 1.0f / std::sqrt(dot(x.data(), x.data(), R) / (float) R + RMS_EPS);
        for (size_t i = 0; i < R; ++i) {
            out[i] = x[i] * scale * norm[i];
        }
    }
};

// A model reading one sequence.
struct session {
    const model &      m;
    std::vector<float> x, scratch, feat, logits;

    explicit session(const model & model)
        : m(model), x(model.cfg.n_res, 0.0f), scratch(model.cfg.n_res), feat(model.cfg.n_res), logits(N_VOCAB) {
        if (m.w_out.empty()) {
            throw std::logic_error("the model has no trained readout");
        }
    }

    const std::vector<float> & feed(uint8_t token) {
        m.step(x, scratch, token);
        m.features(x, feat.data());
        for (size_t k = 0; k < N_VOCAB; ++k) {
            logits[k] = dot(&m.w_out[k * feat.size()], feat.data(), feat.size());
        }
        return logits;
    }
};

// -log softmax(beta z)[y], in bits
inline double nll_bits(const float * z, uint8_t y, double beta) {
    const double top = *std::max_element(z, z + N_VOCAB);
    double sum = 0.0;
    for (int k = 0; k < N_VOCAB; ++k) {
        sum += std::exp(beta * ((double) z[k] - top));
    }
    return (std::log(sum) - beta * ((double) z[y] - top)) / 0.6931471805599453;
}

struct eval_result {
    size_t n        = 0;
    double bits     = 0.0; // per byte
    double accuracy = 0.0;
};

// Next-byte prediction over one uninterrupted sequence.
inline eval_result evaluate(const model & m, const std::vector<uint8_t> & text) {
    if (text.size() < 2) {
        throw std::invalid_argument("evaluation needs at least 2 bytes of text");
    }
    session     s(m);
    eval_result r;
    for (size_t t = 0; t + 1 < text.size(); ++t) {
        const auto & z = s.feed(text[t]);
        r.bits     += nll_bits(z.data(), text[t + 1], 1.0);
        r.accuracy += std::max_element(z.begin(), z.end()) - z.begin() == text[t + 1];
        ++r.n;
    }
    r.bits     /= (double) r.n;
    r.accuracy /= (double) r.n;
    return r;
}

//
// training
//

struct train_params {
    size_t              seq_len      = 512; // the text is cut into sequences this long
    double              val_fraction = 0.1; // of the sequences, from the end of the text
    std::vector<double> lambdas      = { 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000 };
    int                 n_threads    = 1;
    bool                verbose      = true;
};

struct train_result {
    double lambda   = 0.0;
    double val_bits = 0.0;
    double val_acc  = 0.0;
};

// Fits W_out. Each sequence starts from the zero state and every step of it is
// a sample, so the readout is trained on the states a prompt really produces,
// the first ones included. The ridge penalty and the softmax temperature are
// chosen on held-out sequences, then W_out is refit on all of them.
inline train_result train(model & m, const std::vector<uint8_t> & text, const train_params & p) {
    if (p.seq_len < 1 || p.lambdas.empty() || !(p.val_fraction > 0.0 && p.val_fraction < 1.0)) {
        throw std::invalid_argument("need seq_len >= 1, at least one lambda, and val_fraction in (0, 1)");
    }
    for (double l : p.lambdas) {
        if (!(l > 0.0) || !std::isfinite(l)) {
            throw std::invalid_argument("every lambda must be finite and > 0");
        }
    }
    const size_t R     = m.cfg.n_res;
    const size_t n_seq = text.empty() ? 0 : (text.size() - 1) / p.seq_len; // each needs one byte after it
    if (n_seq < 2) {
        throw std::invalid_argument("the training text is too short: it must hold at least two sequences (" +
                                    std::to_string(2 * p.seq_len + 1) + " bytes at this sequence length)");
    }
    const size_t n_val = std::min(n_seq - 1, std::max<size_t>(1, (size_t) std::llround((double) n_seq * p.val_fraction)));

    // features of sequences [s0, s1), as [rows, R], with their targets
    auto collect = [&](size_t s0, size_t s1, std::vector<float> & X, std::vector<uint8_t> & y) {
        X.resize((s1 - s0) * p.seq_len * R);
        y.resize((s1 - s0) * p.seq_len);
        parallel_for(s1 - s0, p.n_threads, [&](size_t i) {
            std::vector<float> x(R, 0.0f), scratch(R);
            for (size_t t = 0; t < p.seq_len; ++t) {
                const size_t pos = (s0 + i) * p.seq_len + t;
                const size_t row = i * p.seq_len + t;
                m.step(x, scratch, text[pos]);
                m.features(x, &X[row * R]);
                y[row] = text[pos + 1];
            }
        });
    };
    // A fixed batch size, so the sums (and the model) do not depend on the
    // number of threads.
    const size_t batch = std::max<size_t>(1, std::min<size_t>(8192, (size_t(1) << 26) / R) / p.seq_len);
    using batch_fn = std::function<void(const std::vector<float> &, const std::vector<uint8_t> &)>;
    auto for_batches = [&](size_t s0, size_t s1, const batch_fn & fn) {
        std::vector<float>   X;
        std::vector<uint8_t> y;
        for (size_t s = s0; s < s1; s += batch) {
            collect(s, std::min(s1, s + batch), X, y);
            fn(X, y);
        }
    };

    normal_equations fit(R), val(R);
    for_batches(0, n_seq - n_val, [&](const std::vector<float> & X, const std::vector<uint8_t> & y) {
        fit.accumulate(X, y, p.n_threads);
        if (p.verbose) {
            fprintf(stderr, "\r  states: %zu / %zu", fit.n_rows, (n_seq - n_val) * p.seq_len);
        }
    });
    if (p.verbose) {
        fprintf(stderr, "\n  %10s %12s %12s %10s\n", "lambda", "bits/byte", "temperature", "accuracy");
    }

    // held-out logits of every candidate, from one pass over the states
    struct candidate { double lambda; std::vector<float> w, z; };
    std::vector<candidate> cands;
    for (double l : p.lambdas) {
        candidate c{ l, {}, {} };
        if (fit.solve(l, p.n_threads, c.w)) {
            cands.push_back(std::move(c));
        } else if (p.verbose) {
            fprintf(stderr, "  %10.3g  X^T X + lambda I is numerically singular: rejected\n", l);
        }
    }
    if (cands.empty()) {
        throw std::runtime_error("every lambda leaves the normal equations singular: use larger ones");
    }
    std::vector<uint8_t> val_y;
    for_batches(n_seq - n_val, n_seq, [&](const std::vector<float> & X, const std::vector<uint8_t> & y) {
        val.accumulate(X, y, p.n_threads);
        for (auto & c : cands) {
            const size_t base = c.z.size();
            c.z.resize(base + y.size() * N_VOCAB);
            parallel_for(y.size(), p.n_threads, [&](size_t t) {
                for (size_t k = 0; k < N_VOCAB; ++k) {
                    c.z[base + t * N_VOCAB + k] = dot(&c.w[k * R], &X[t * R], R);
                }
            });
        }
        val_y.insert(val_y.end(), y.begin(), y.end());
    });

    train_result best;
    double best_temperature = 0.0;
    best.val_bits = std::numeric_limits<double>::infinity();
    for (const auto & c : cands) {
        auto mean_bits = [&](double beta) {
            std::vector<double> part((val_y.size() + 1023) / 1024, 0.0);
            parallel_for(part.size(), p.n_threads, [&](size_t b) {
                for (size_t t = b * 1024; t < std::min(val_y.size(), (b + 1) * 1024); ++t) {
                    part[b] += nll_bits(&c.z[t * N_VOCAB], val_y[t], beta);
                }
            });
            double sum = 0.0;
            for (double v : part) {
                sum += v;
            }
            return sum / (double) val_y.size();
        };
        // Least squares on one-hot targets gives probabilities, not logits.
        // The loss is convex in the scale that turns one into the other, so a
        // golden-section search over log(scale) finds its minimum.
        const double g  = 0.6180339887498949;
        double lo = std::log(1e-2), hi = std::log(1e4);
        double a  = hi - g * (hi - lo), b = lo + g * (hi - lo);
        double fa = mean_bits(std::exp(a)), fb = mean_bits(std::exp(b));
        for (int i = 0; i < 32; ++i) {
            if (fa < fb) {
                hi = b; b = a; fb = fa;
                a  = hi - g * (hi - lo);
                fa = mean_bits(std::exp(a));
            } else {
                lo = a; a = b; fa = fb;
                b  = lo + g * (hi - lo);
                fb = mean_bits(std::exp(b));
            }
        }
        const double temperature = std::exp(0.5 * (lo + hi));
        const double bits        = mean_bits(temperature);
        size_t hits = 0;
        for (size_t t = 0; t < val_y.size(); ++t) {
            const float * z = &c.z[t * N_VOCAB];
            hits += std::max_element(z, z + N_VOCAB) - z == val_y[t];
        }
        const double acc = (double) hits / (double) val_y.size();
        if (p.verbose) {
            fprintf(stderr, "  %10.3g %12.4f %12.4g %10.4f\n", c.lambda, bits, temperature, acc);
        }
        if (bits < best.val_bits) {
            best.lambda      = c.lambda;
            best.val_bits    = bits;
            best.val_acc     = acc;
            best_temperature = temperature;
        }
    }

    fit.add(val);
    if (!fit.solve(best.lambda, p.n_threads, m.w_out)) {
        throw std::runtime_error("the final least-squares solve is numerically singular");
    }
    m.temperature = (float) best_temperature;
    for (auto & w : m.w_out) {
        w *= m.temperature;
    }
    return best;
}

//
// GGUF (version 3, little endian): magic, version, counts, key-value pairs,
// tensor descriptions, then the 32-byte aligned tensor data
//

enum gguf_kind : uint32_t {
    G_U8 = 0, G_I8 = 1, G_U16 = 2, G_I16 = 3, G_U32 = 4, G_I32 = 5, G_F32 = 6,
    G_BOOL = 7, G_STR = 8, G_ARR = 9, G_U64 = 10, G_I64 = 11, G_F64 = 12,
};

struct byte_writer {
    std::string buf;

    void uint(uint64_t v, int n_bytes) {
        for (int i = 0; i < n_bytes; ++i) {
            buf.push_back((char) (v >> (8 * i)));
        }
    }
    void u32(uint32_t v) { uint(v, 4); }
    void u64(uint64_t v) { uint(v, 8); }
    void f32(float v) {
        uint32_t bits;
        static_assert(sizeof(bits) == sizeof(v), "float must be 32 bits");
        std::memcpy(&bits, &v, sizeof(bits));
        u32(bits);
    }
    void str(const std::string & s) { u64(s.size()); buf += s; }
    void pad(size_t align) { buf.resize((buf.size() + align - 1) / align * align, '\0'); }
};

// Token text in the escape format of llama.cpp's RWKV tokenizer.
inline std::string byte_token(int b) {
    switch (b) {
        case '\t': return "\\t";
        case '\n': return "\\n";
        case '\r': return "\\r";
        case '\\': return "\\\\";
        default: break;
    }
    if (b >= 0x20 && b < 0x7f) {
        return std::string(1, (char) b);
    }
    char hex[8];
    snprintf(hex, sizeof(hex), "\\x%02x", b);
    return hex;
}

// online: let llama_esn_update_readout adapt the model in llama.cpp (ridge)
inline void save_gguf(const model & m, const std::string & path, bool online = false) {
    if (m.w_out.empty()) {
        throw std::logic_error("the model has no trained readout");
    }
    const uint64_t R = m.cfg.n_res, E = m.cfg.n_embd, V = N_VOCAB;

    byte_writer kv;
    uint64_t    n_kv = 0;
    auto key  = [&](const char * k, gguf_kind t) { kv.str(k); kv.u32(t); ++n_kv; };
    auto u32  = [&](const char * k, uint32_t v)  { key(k, G_U32);  kv.u32(v); };
    auto f32  = [&](const char * k, float v)     { key(k, G_F32);  kv.f32(v); };
    auto flag = [&](const char * k, bool v)      { key(k, G_BOOL); kv.uint(v, 1); };
    auto str  = [&](const char * k, const char * v) { key(k, G_STR); kv.str(v); };

    str("general.architecture", "esn");
    str("general.name",         "ESN Model");
    u32("general.file_type",    0); // all F32
    u32("esn.vocab_size",       (uint32_t) V);
    u32("esn.embedding_length", m.cfg.n_embd);
    u32("esn.context_length",   m.cfg.n_ctx);
    u32("esn.block_count",      1);
    f32("esn.attention.layer_norm_rms_epsilon", RMS_EPS);
    u32("esn.reservoir_size",   m.cfg.n_res);
    f32("esn.spectral_radius",  m.cfg.spectral_radius);
    f32("esn.sparsity",         m.cfg.connectivity);
    f32("esn.leaking_rate",     m.cfg.leaking_rate);
    f32("esn.input_scaling",    m.cfg.input_scaling);
    f32("esn.feedback_scaling", m.cfg.feedback_scaling);
    if (!m.w_fb.empty()) {
        flag("esn.feedback_token", true);
    }
    u32("esn.activation_type",  m.cfg.act);
    if (m.temperature > 0.0f) {
        f32("esn.output_temperature", m.temperature);
    }
    if (online) {
        if (!(m.temperature > 0.0f)) {
            throw std::logic_error("online ridge updates need the readout's temperature");
        }
        flag("esn.online_learning.enabled",  true);
        f32 ("esn.online_learning.rate",     1e-4f);
        f32 ("esn.online_learning.reg",      1.0f);
        u32 ("esn.online_learning.buf_size", 64);
        u32 ("esn.online_learning.mode",     0);
        f32 ("esn.online_learning.decay",    0.0f);
        flag("esn.freeze_reservoir",         true);
        u32 ("esn.replay_window",            256);
    }
    str("tokenizer.ggml.model", "rwkv");
    key("tokenizer.ggml.tokens", G_ARR);
    kv.u32(G_STR);
    kv.u64(V);
    for (int b = 0; b < N_VOCAB; ++b) {
        kv.str(byte_token(b));
    }
    key("tokenizer.ggml.token_type", G_ARR);
    kv.u32(G_I32);
    kv.u64(V);
    for (int b = 0; b < N_VOCAB; ++b) {
        kv.u32(1); // normal
    }
    flag("tokenizer.ggml.add_bos_token", false);
    flag("tokenizer.ggml.add_eos_token", false);

    std::vector<float> dense(R * R, 0.0f);
    for (size_t r = 0; r < R; ++r) {
        for (size_t k = m.w_res.row_begin[r]; k < m.w_res.row_begin[r + 1]; ++k) {
            dense[r * R + m.w_res.col[k]] = m.w_res.val[k];
        }
    }

    // ne[0] is the contiguous dimension
    struct tensor { const char * name; std::vector<uint64_t> ne; const std::vector<float> * data; };
    std::vector<tensor> tensors = {
        { "token_embd.weight",            { E, V }, &m.tok_embd },
        { "esn_input_weights.weight",     { E, R }, &m.w_in     },
        { "esn_reservoir_weights.weight", { R, R }, &dense      },
        { "output_norm.weight",           { R },    &m.norm     },
        { "esn_output_weights.weight",    { R, V }, &m.w_out    },
        { "esn_input_table.weight",       { R, V }, &m.drive    },
    };
    if (!m.w_fb.empty())  { tensors.push_back({ "esn_feedback_weights.weight", { R, V }, &m.w_fb  }); }
    if (!m.b_in.empty())  { tensors.push_back({ "esn_input_bias.weight",       { R },    &m.b_in  }); }
    if (!m.b_res.empty()) { tensors.push_back({ "esn_reservoir_bias.weight",   { R },    &m.b_res }); }

    byte_writer head;
    head.buf = "GGUF";
    head.u32(3);
    head.u64(tensors.size());
    head.u64(n_kv);
    head.buf += kv.buf;
    uint64_t offset = 0;
    for (const auto & t : tensors) {
        head.str(t.name);
        head.u32((uint32_t) t.ne.size());
        for (uint64_t n : t.ne) {
            head.u64(n);
        }
        head.u32(0); // F32
        head.u64(offset);
        offset += (t.data->size() * 4 + 31) / 32 * 32;
    }
    head.pad(32);

    std::ofstream out(path, std::ios::binary);
    out.write(head.buf.data(), (std::streamsize) head.buf.size());
    for (const auto & t : tensors) {
        byte_writer data;
        data.buf.reserve(t.data->size() * 4 + 32);
        for (float v : *t.data) {
            data.f32(v);
        }
        data.pad(32);
        out.write(data.buf.data(), (std::streamsize) data.buf.size());
    }
    out.close();
    if (!out) {
        throw std::runtime_error("cannot write " + path);
    }
}

inline std::vector<uint8_t> read_file(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open " + path);
    }
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (in.bad()) {
        throw std::runtime_error("cannot read " + path);
    }
    return data;
}

// Loads a byte-level ESN whose tensors are F32, from save_gguf or from
// scripts/esn_training.py. Anything else is an error.
inline model load_gguf(const std::string & path) {
    const std::vector<uint8_t> file = read_file(path);
    size_t pos = 0;
    auto fail = [&](const std::string & why) { throw std::runtime_error(path + ": " + why); };
    auto take = [&](uint64_t n) {
        if (n > file.size() - pos) {
            fail("truncated file");
        }
        const uint8_t * p = file.data() + pos;
        pos += (size_t) n;
        return p;
    };
    auto uint = [&](int n_bytes) {
        const uint8_t * p = take((uint64_t) n_bytes);
        uint64_t v = 0;
        for (int i = 0; i < n_bytes; ++i) {
            v |= (uint64_t) p[i] << (8 * i);
        }
        return v;
    };
    auto to_f32 = [](uint32_t bits) {
        float v;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    };
    auto str = [&]() {
        const uint64_t  n = uint(8);
        const uint8_t * p = take(n);
        return std::string(p, p + n);
    };

    if (std::memcmp(take(4), "GGUF", 4) != 0) {
        fail("not a GGUF file");
    }
    if (uint(4) != 3) {
        fail("only little-endian GGUF version 3 is supported");
    }
    const uint64_t n_tensors = uint(8), n_kv = uint(8);

    std::map<std::string, double>      num;
    std::map<std::string, std::string> text;
    static const int size_of[] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
    for (uint64_t i = 0; i < n_kv; ++i) {
        const std::string k = str();
        const uint32_t    t = (uint32_t) uint(4);
        if (t == G_STR) {
            text[k] = str();
        } else if (t == G_ARR) {
            const uint32_t et = (uint32_t) uint(4);
            const uint64_t n  = uint(8);
            if (et == G_STR) {
                for (uint64_t j = 0; j < n; ++j) {
                    str();
                }
            } else if (et <= G_F64 && et != G_ARR && n <= file.size()) {
                take(n * (uint64_t) size_of[et]);
            } else {
                fail("bad array " + k);
            }
        } else if (t == G_F32) {
            num[k] = to_f32((uint32_t) uint(4));
        } else if (t == G_U32 || t == G_BOOL) {
            num[k] = (double) uint(size_of[t]);
        } else if (t <= G_F64) {
            take((uint64_t) size_of[t]); // no key read below has another type
        } else {
            fail("bad value type for " + k);
        }
    }
    auto get = [&](const char * k) {
        const auto it = num.find(k);
        if (it == num.end()) {
            fail(std::string("missing key ") + k);
        }
        return it->second;
    };
    auto get_or = [&](const char * k, double def) {
        const auto it = num.find(k);
        return it == num.end() ? def : it->second;
    };
    if (text["general.architecture"] != "esn") {
        fail("not an ESN model");
    }
    if (text["tokenizer.ggml.model"] != "rwkv") {
        fail("not a byte-level model");
    }

    model m;
    m.cfg.n_res            = (uint32_t) get("esn.reservoir_size");
    m.cfg.n_embd           = (uint32_t) get("esn.embedding_length");
    m.cfg.n_ctx            = (uint32_t) get("esn.context_length");
    m.cfg.spectral_radius  = (float)    get("esn.spectral_radius");
    m.cfg.connectivity     = (float)    get("esn.sparsity");
    m.cfg.leaking_rate     = (float)    get("esn.leaking_rate");
    m.cfg.input_scaling    = (float)    get("esn.input_scaling");
    m.cfg.feedback_scaling = (float)    get_or("esn.feedback_scaling", 0.0);
    m.cfg.act              = (uint32_t) get_or("esn.activation_type", 0.0);
    m.temperature          = (float)    get_or("esn.output_temperature", 0.0);
    m.cfg.validate();
    if (m.cfg.feedback_scaling > 0.0f && get_or("esn.feedback_token", 0.0) == 0.0) {
        fail("feedback without esn.feedback_token: the model must be retrained");
    }
    if (get_or("esn.bidirectional", 0.0) != 0.0 || get_or("esn.n_levels", 1.0) != 1.0 ||
        get_or("esn.lateral_links", 0.0) != 0.0 || get_or("esn.top_down_mod", 0.0) != 0.0) {
        fail("bidirectional and hierarchical reservoirs are not supported");
    }

    struct info { std::vector<uint64_t> ne; uint32_t type; uint64_t offset; };
    std::map<std::string, info> infos;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        const std::string name = str();
        info              t;
        const uint64_t    n_dims = uint(4);
        if (n_dims < 1 || n_dims > 4) {
            fail("bad shape of " + name);
        }
        for (uint64_t d = 0; d < n_dims; ++d) {
            t.ne.push_back(uint(8));
        }
        t.type   = (uint32_t) uint(4);
        t.offset = uint(8);
        infos[name] = t;
    }
    const uint64_t align = (uint64_t) get_or("general.alignment", 32.0);
    if (align == 0) {
        fail("bad alignment");
    }
    const uint64_t data_begin = (pos + align - 1) / align * align;

    auto tensor = [&](const char * name, std::vector<uint64_t> ne, bool required) {
        std::vector<float> v;
        const auto it = infos.find(name);
        if (it == infos.end()) {
            if (required) {
                fail(std::string("missing tensor ") + name);
            }
            return v;
        }
        if (it->second.ne != ne) {
            fail(std::string("unexpected shape of ") + name);
        }
        if (it->second.type != 0) {
            fail(std::string(name) + " is not F32: only unquantized models are supported");
        }
        uint64_t n = 1;
        for (uint64_t d : ne) {
            n *= d; // each at most 2^20, two at most
        }
        if (data_begin > file.size() || it->second.offset > file.size() - data_begin) {
            fail("truncated file");
        }
        pos = (size_t) (data_begin + it->second.offset);
        const uint8_t * p = take(n * 4);
        v.resize((size_t) n);
        for (size_t i = 0; i < v.size(); ++i, p += 4) {
            v[i] = to_f32((uint32_t) p[0] | (uint32_t) p[1] << 8 | (uint32_t) p[2] << 16 | (uint32_t) p[3] << 24);
        }
        return v;
    };
    const uint64_t R = m.cfg.n_res, E = m.cfg.n_embd, V = N_VOCAB;
    m.tok_embd = tensor("token_embd.weight",           { E, V }, true);
    m.w_in     = tensor("esn_input_weights.weight",    { E, R }, true);
    m.norm     = tensor("output_norm.weight",          { R },    true);
    m.w_out    = tensor("esn_output_weights.weight",   { R, V }, true);
    m.b_in     = tensor("esn_input_bias.weight",       { R },    false);
    m.b_res    = tensor("esn_reservoir_bias.weight",   { R },    false);
    m.cfg.use_bias = !m.b_in.empty() || !m.b_res.empty();
    if (m.cfg.feedback_scaling > 0.0f) {
        m.w_fb = tensor("esn_feedback_weights.weight", { R, V }, true);
    }
    const std::vector<float> dense = tensor("esn_reservoir_weights.weight", { R, R }, true);
    m.w_res.row_begin.push_back(0);
    for (size_t r = 0; r < R; ++r) {
        for (size_t c = 0; c < R; ++c) {
            if (dense[r * R + c] != 0.0f) {
                m.w_res.col.push_back((int32_t) c);
                m.w_res.val.push_back(dense[r * R + c]);
            }
        }
        m.w_res.row_begin.push_back(m.w_res.col.size());
    }
    m.drive = tensor("esn_input_table.weight", { R, V }, false);
    if (m.drive.empty()) {
        m.build_drive();
    }
    return m;
}

} // namespace esn_scratch
