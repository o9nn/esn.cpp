// An Echo State Network from first principles: C++11 standard library only.
//
// Everything needed to train an ESN language model, run it, adapt it online
// and exchange it with llama.cpp is in this header: random numbers, half
// floats, ggml's F16 / Q8_0 / Q4_0 formats and the rounding its CPU backend
// applies, the spectral radius (Arnoldi + shifted QR), the sparse recurrence,
// ridge regression (Cholesky), RLS and SGD training, logit calibration, a
// multi-sequence runtime with state save/restore, feedback-driven readout
// adaptation with the semantics and return codes of llama.cpp's llama_esn_*
// API, JSON configs, and GGUF reading and writing. It uses no ggml, BLAS,
// LAPACK or Python.
//
//   x(t) = (1 - a) x(t-1) + a f(W_res x(t-1) + d[token(t)])
//   z(t) = W_out (norm * x(t) / rms(x(t)))
//
// d[k] = s_in W_in e_k + b_in + b_res + s_fb W_fb[k] is everything the
// pre-activation gets from the input token. Only W_out is trained. This is
// the recurrence of llm_build_esn in src/llama-model.cpp, and every matrix
// product rounds its vector operand as ggml's CPU backend does, so logits
// agree with llama.cpp's to float rounding (tests/test-esn-trainer.cpp).

#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace esn {

constexpr float RMS_EPS = 1e-6f; // esn.attention.layer_norm_rms_epsilon

//
// threads
//

// A fixed set of threads that runs fn(i) for i in [0, n). Every use below
// writes disjoint data per i, so results do not depend on the thread count.
// run() is not reentrant: a task must not call run() on the same pool.
class thread_pool {
public:
    explicit thread_pool(int n_threads) {
        for (int t = 1; t < std::max(1, n_threads); ++t) {
            workers.push_back(std::thread(&thread_pool::loop, this));
        }
    }

    ~thread_pool() {
        {
            std::lock_guard<std::mutex> lock(mu);
            stopping = true;
        }
        cv_work.notify_all();
        for (size_t t = 0; t < workers.size(); ++t) {
            workers[t].join();
        }
    }

    int size() const { return (int) workers.size() + 1; }

    void run(size_t n, const std::function<void(size_t)> & fn) {
        if (workers.empty() || n <= 1) {
            for (size_t i = 0; i < n; ++i) {
                fn(i);
            }
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mu);
            job   = &fn;
            job_n = n;
            next  = 0;
            busy  = workers.size();
            ++generation;
        }
        cv_work.notify_all();
        work(fn, n);
        std::unique_lock<std::mutex> lock(mu);
        cv_done.wait(lock, [this]() { return busy == 0; });
        job = nullptr;
    }

private:
    std::vector<std::thread>             workers;
    std::mutex                           mu;
    std::condition_variable              cv_work, cv_done;
    const std::function<void(size_t)> *  job        = nullptr;
    size_t                               job_n      = 0;
    std::atomic<size_t>                  next{0};
    size_t                               busy       = 0;
    uint64_t                             generation = 0;
    bool                                 stopping   = false;

    void work(const std::function<void(size_t)> & fn, size_t n) {
        for (size_t i = next++; i < n; i = next++) {
            fn(i);
        }
    }

    void loop() {
        uint64_t seen = 0;
        for (;;) {
            const std::function<void(size_t)> * fn;
            size_t n;
            {
                std::unique_lock<std::mutex> lock(mu);
                cv_work.wait(lock, [&]() { return stopping || generation != seen; });
                if (stopping) {
                    return;
                }
                seen = generation;
                fn   = job;
                n    = job_n;
            }
            work(*fn, n);
            std::lock_guard<std::mutex> lock(mu);
            if (--busy == 0) {
                cv_done.notify_one();
            }
        }
    }
};

// fn(begin, end) over [0, n) in chunks of about `grain`, on pool if given
inline void parallel_ranges(thread_pool * pool, size_t n, size_t grain, const std::function<void(size_t, size_t)> & fn) {
    grain = std::max<size_t>(1, grain);
    const size_t n_chunks = (n + grain - 1) / grain;
    if (pool == nullptr || n_chunks <= 1) {
        fn(0, n);
        return;
    }
    pool->run(n_chunks, [&](size_t c) { fn(c * grain, std::min(n, (c + 1) * grain)); });
}

//
// random numbers
//

// xoshiro256++ seeded by splitmix64. The distributions of <random> differ
// between standard libraries; this gives one sequence per seed everywhere.
struct rng {
    uint64_t s[4];

    explicit rng(uint64_t seed) {
        for (int i = 0; i < 4; ++i) {
            seed += 0x9e3779b97f4a7c15ull;
            uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
            s[i] = z ^ (z >> 31);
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
        return (double) (next() >> 11) / 9007199254740992.0; // 2^53
    }

    // N(0, 1), Box-Muller
    double normal() {
        const double r = std::sqrt(-2.0 * std::log(1.0 - uniform()));
        return r * std::cos(6.283185307179586 * uniform());
    }
};

//
// half floats: IEEE 754 binary16, rounded to nearest even
//

inline uint16_t fp32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t       mant = x & 0x7fffffu;
    const int32_t  exp  = (int32_t) ((x >> 23) & 0xffu);
    if (exp == 0xff) { // inf, nan (kept quiet)
        return (uint16_t) (sign | 0x7c00u | (mant ? 0x200u | (mant >> 13) : 0u));
    }
    const int32_t e = exp - 127 + 15;
    if (e >= 0x1f) {
        return (uint16_t) (sign | 0x7c00u);
    }
    if (e <= 0) { // subnormal half, or zero
        if (e < -10) {
            return (uint16_t) sign;
        }
        mant |= 0x800000u;
        const uint32_t shift = (uint32_t) (14 - e);
        uint32_t       half  = mant >> shift;
        const uint32_t rem   = mant & ((1u << shift) - 1u);
        const uint32_t mid   = 1u << (shift - 1u);
        if (rem > mid || (rem == mid && (half & 1u))) {
            ++half;
        }
        return (uint16_t) (sign | half);
    }
    uint32_t       half = ((uint32_t) e << 10) | (mant >> 13);
    const uint32_t rem  = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) {
        ++half; // a carry into the exponent is the correct result, inf included
    }
    return (uint16_t) (sign | half);
}

inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        const float v = (float) mant * 5.9604644775390625e-8f; // 2^-24, exact
        return sign ? -v : v;
    } else if (exp == 0x1f) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

//
// tensor types: ggml's storage formats
//

enum tensor_type : uint32_t { TYPE_F32 = 0, TYPE_F16 = 1, TYPE_Q4_0 = 2, TYPE_Q8_0 = 8 };

inline bool type_supported(uint32_t t) {
    return t == TYPE_F32 || t == TYPE_F16 || t == TYPE_Q4_0 || t == TYPE_Q8_0;
}

inline const char * type_name(uint32_t t) {
    switch (t) {
        case TYPE_F32:  return "f32";
        case TYPE_F16:  return "f16";
        case TYPE_Q4_0: return "q4_0";
        case TYPE_Q8_0: return "q8_0";
        default:        return "unsupported";
    }
}

inline size_t block_elems(uint32_t t) { return t == TYPE_Q4_0 || t == TYPE_Q8_0 ? 32 : 1; }

inline size_t block_bytes(uint32_t t) {
    switch (t) {
        case TYPE_F32:  return 4;
        case TYPE_F16:  return 2;
        case TYPE_Q4_0: return 2 + 16; // fp16 scale, 32 4-bit values
        case TYPE_Q8_0: return 2 + 32; // fp16 scale, 32 int8 values
        default:        return 0;
    }
}

inline size_t row_bytes(uint32_t t, size_t n) { return n / block_elems(t) * block_bytes(t); }

inline void put_fp16(uint8_t * p, uint16_t h) {
    p[0] = (uint8_t) h;
    p[1] = (uint8_t) (h >> 8);
}

inline uint16_t get_fp16(const uint8_t * p) { return (uint16_t) (p[0] | (p[1] << 8)); }

inline float get_f32(const uint8_t * p) {
    const uint32_t bits = (uint32_t) p[0] | (uint32_t) p[1] << 8 | (uint32_t) p[2] << 16 | (uint32_t) p[3] << 24;
    float v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

inline void put_f32(uint8_t * p, float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    for (int i = 0; i < 4; ++i) {
        p[i] = (uint8_t) (bits >> (8 * i));
    }
}

// n values to type t's storage, as ggml's reference quantizers do
inline void quantize_row(uint32_t t, const float * x, size_t n, uint8_t * out) {
    switch (t) {
        case TYPE_F32:
            for (size_t i = 0; i < n; ++i) {
                put_f32(out + 4 * i, x[i]);
            }
            break;
        case TYPE_F16:
            for (size_t i = 0; i < n; ++i) {
                put_fp16(out + 2 * i, fp32_to_fp16(x[i]));
            }
            break;
        case TYPE_Q8_0:
            for (size_t b = 0; b < n / 32; ++b, x += 32, out += 34) {
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    amax = std::max(amax, std::fabs(x[j]));
                }
                const float d  = amax / 127.0f;
                const float id = d != 0.0f ? 1.0f / d : 0.0f;
                put_fp16(out, fp32_to_fp16(d));
                for (int j = 0; j < 32; ++j) {
                    out[2 + j] = (uint8_t) (int8_t) std::round(x[j] * id);
                }
            }
            break;
        case TYPE_Q4_0:
            for (size_t b = 0; b < n / 32; ++b, x += 32, out += 18) {
                float amax = 0.0f, max = 0.0f; // the value of largest magnitude, with its sign
                for (int j = 0; j < 32; ++j) {
                    if (amax < std::fabs(x[j])) {
                        amax = std::fabs(x[j]);
                        max  = x[j];
                    }
                }
                const float d  = max / -8.0f;
                const float id = d != 0.0f ? 1.0f / d : 0.0f;
                put_fp16(out, fp32_to_fp16(d));
                for (int j = 0; j < 16; ++j) {
                    const int q0 = std::min(15, (int) (int8_t) (x[j]      * id + 8.5f));
                    const int q1 = std::min(15, (int) (int8_t) (x[j + 16] * id + 8.5f));
                    out[2 + j] = (uint8_t) (q0 | (q1 << 4));
                }
            }
            break;
        default:
            throw std::invalid_argument(std::string("cannot quantize to ") + type_name(t));
    }
}

inline void dequantize_row(uint32_t t, const uint8_t * in, size_t n, float * out) {
    switch (t) {
        case TYPE_F32:
            for (size_t i = 0; i < n; ++i) {
                out[i] = get_f32(in + 4 * i);
            }
            break;
        case TYPE_F16:
            for (size_t i = 0; i < n; ++i) {
                out[i] = fp16_to_fp32(get_fp16(in + 2 * i));
            }
            break;
        case TYPE_Q8_0:
            for (size_t b = 0; b < n / 32; ++b, in += 34, out += 32) {
                const float d = fp16_to_fp32(get_fp16(in));
                for (int j = 0; j < 32; ++j) {
                    out[j] = (float) (int8_t) in[2 + j] * d;
                }
            }
            break;
        case TYPE_Q4_0:
            for (size_t b = 0; b < n / 32; ++b, in += 18, out += 32) {
                const float d = fp16_to_fp32(get_fp16(in));
                for (int j = 0; j < 16; ++j) {
                    out[j]      = (float) ((in[2 + j] & 0x0f) - 8) * d;
                    out[j + 16] = (float) ((in[2 + j] >> 4)   - 8) * d;
                }
            }
            break;
        default:
            throw std::invalid_argument(std::string("cannot dequantize ") + type_name(t));
    }
}

// The vector ggml's CPU backend multiplies a matrix of type t with: x
// converted to the type's vec_dot_type and back. F16 matrices take F16
// vectors; Q8_0 and Q4_0 ones take Q8_0 blocks, which its x86 quantizer
// rounds as q = rint(x * 127 / amax) with the scale amax / 127 stored as F16.
inline void round_like_vec_dot(uint32_t t, const float * x, size_t n, float * out) {
    switch (t) {
        case TYPE_F32:
            std::copy(x, x + n, out);
            break;
        case TYPE_F16:
            for (size_t i = 0; i < n; ++i) {
                out[i] = fp16_to_fp32(fp32_to_fp16(x[i]));
            }
            break;
        case TYPE_Q4_0:
        case TYPE_Q8_0:
            for (size_t b = 0; b < n / 32; ++b, x += 32, out += 32) {
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    amax = std::max(amax, std::fabs(x[j]));
                }
                const float id = amax != 0.0f ? 127.0f / amax : 0.0f;
                const float d  = fp16_to_fp32(fp32_to_fp16(amax / 127.0f));
                for (int j = 0; j < 32; ++j) {
                    out[j] = std::nearbyint(x[j] * id) * d;
                }
            }
            break;
        default:
            throw std::invalid_argument(std::string("unsupported type ") + type_name(t));
    }
}

//
// linear algebra
//

// Independent partial sums let the compiler vectorize without -ffast-math.
template <typename T, typename U>
T dot(const T * a, const U * b, size_t n) {
    constexpr size_t L = 16;
    T lane[L] = {};
    size_t i = 0;
    for (; i + L <= n; i += L) {
        for (size_t l = 0; l < L; ++l) {
            lane[l] += a[i + l] * (T) b[i + l];
        }
    }
    T sum = 0;
    for (; i < n; ++i) {
        sum += a[i] * (T) b[i];
    }
    for (size_t l = 0; l < L; ++l) {
        sum += lane[l];
    }
    return sum;
}

// Compressed sparse rows. At 10% connectivity a reservoir step costs a tenth
// of the dense product.
struct sparse_matrix {
    std::vector<size_t>  row_begin; // [rows + 1]
    std::vector<int32_t> col;
    std::vector<float>   val;

    size_t rows() const { return row_begin.empty() ? 0 : row_begin.size() - 1; }

    template <typename T>
    T row_dot(size_t r, const T * x) const {
        T      s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        size_t k  = row_begin[r];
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

    static sparse_matrix from_dense(const float * a, size_t rows, size_t cols) {
        sparse_matrix m;
        m.row_begin.push_back(0);
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < cols; ++c) {
                if (a[r * cols + c] != 0.0f) {
                    m.col.push_back((int32_t) c);
                    m.val.push_back(a[r * cols + c]);
                }
            }
            m.row_begin.push_back(m.col.size());
        }
        return m;
    }
};

// A weight matrix: rows x cols, row major, stored in one of the tensor
// types. raw holds the storage bytes (empty for F32); the values themselves
// are kept dequantized, sparse when mostly zero, for computing with.
struct matrix {
    uint32_t             type = TYPE_F32;
    size_t               rows = 0, cols = 0;
    std::vector<uint8_t> raw;
    std::vector<float>   dense;
    sparse_matrix        sparse;
    bool                 is_sparse = false;

    bool empty() const { return rows == 0; }

    size_t nonzeros() const {
        if (is_sparse) {
            return sparse.val.size();
        }
        return (size_t) std::count_if(dense.begin(), dense.end(), [](float v) { return v != 0.0f; });
    }

    // values rounded to `type`
    static matrix make(uint32_t type, size_t rows, size_t cols, const float * values) {
        if (!type_supported(type) || cols % block_elems(type) != 0) {
            throw std::invalid_argument(std::string("a ") + type_name(type) + " matrix needs a row length that is a multiple of " +
                                        std::to_string(block_elems(type)));
        }
        matrix m;
        m.type = type;
        m.rows = rows;
        m.cols = cols;
        if (type == TYPE_F32) {
            m.dense.assign(values, values + rows * cols);
        } else {
            const size_t rb = row_bytes(type, cols);
            m.raw.resize(rows * rb);
            for (size_t r = 0; r < rows; ++r) {
                quantize_row(type, values + r * cols, cols, &m.raw[r * rb]);
            }
            m.dense.resize(rows * cols);
            for (size_t r = 0; r < rows; ++r) {
                dequantize_row(type, &m.raw[r * rb], cols, &m.dense[r * cols]);
            }
        }
        m.compact();
        return m;
    }

    static matrix from_raw(uint32_t type, size_t rows, size_t cols, const uint8_t * data) {
        if (!type_supported(type) || cols % block_elems(type) != 0) {
            throw std::invalid_argument("unsupported tensor layout");
        }
        matrix m;
        m.type = type;
        m.rows = rows;
        m.cols = cols;
        const size_t rb = row_bytes(type, cols);
        if (type != TYPE_F32) {
            m.raw.assign(data, data + rows * rb);
        }
        m.dense.resize(rows * cols);
        for (size_t r = 0; r < rows; ++r) {
            dequantize_row(type, data + r * rb, cols, &m.dense[r * cols]);
        }
        m.compact();
        return m;
    }

    // dequantized row r
    void row(size_t r, float * out) const {
        if (!is_sparse) {
            std::copy(&dense[r * cols], &dense[r * cols] + cols, out);
            return;
        }
        std::fill(out, out + cols, 0.0f);
        for (size_t k = sparse.row_begin[r]; k < sparse.row_begin[r + 1]; ++k) {
            out[sparse.col[k]] = sparse.val[k];
        }
    }

    float row_dot(size_t r, const float * x) const {
        return is_sparse ? sparse.row_dot(r, x) : dot(&dense[r * cols], x, cols);
    }

    // y = W x for an x already rounded with round_like_vec_dot(type, ...)
    void mul(const float * x, float * y, thread_pool * pool) const {
        const size_t work  = is_sparse ? sparse.val.size() : rows * cols;
        const size_t grain = work >= (size_t(1) << 18) && pool ? std::max<size_t>(1, rows / (4 * (size_t) pool->size())) : rows;
        parallel_ranges(pool, rows, grain, [&](size_t r0, size_t r1) {
            for (size_t r = r0; r < r1; ++r) {
                y[r] = row_dot(r, x);
            }
        });
    }

    // storage bytes of row r
    std::vector<uint8_t> row_storage(size_t r) const {
        std::vector<uint8_t> out(row_bytes(type, cols));
        if (type != TYPE_F32) {
            std::copy(&raw[r * out.size()], &raw[r * out.size()] + out.size(), out.begin());
        } else {
            std::vector<float> v(cols);
            row(r, v.data());
            quantize_row(TYPE_F32, v.data(), cols, out.data());
        }
        return out;
    }

private:
    void compact() {
        const size_t nz = nonzeros();
        if (rows > 1 && nz < dense.size() / 2) {
            sparse    = sparse_matrix::from_dense(dense.data(), rows, cols);
            is_sparse = true;
            std::vector<float>().swap(dense);
        }
    }
};

// Largest eigenvalue modulus of an upper Hessenberg matrix H (m x m, row
// major): QR iteration with Wilkinson shifts, deflating from the bottom.
inline double hessenberg_radius(const std::vector<double> & H_in, size_t m) {
    typedef std::complex<double> cplx;
    std::vector<cplx> H(H_in.begin(), H_in.end());
    auto at = [&](size_t i, size_t j) -> cplx & { return H[i * m + j]; };

    const double eps = std::numeric_limits<double>::epsilon();
    double radius = 0.0;
    size_t hi     = m; // the active block ends at row hi - 1
    int    iter   = 0;
    while (hi > 0) {
        size_t lo = hi - 1; // the active block starts below the last negligible subdiagonal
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
        std::vector<std::pair<cplx, cplx> > rot(hi - lo - 1);
        for (size_t i = lo; i < hi; ++i) {
            at(i, i) -= shift;
        }
        for (size_t k = lo; k + 1 < hi; ++k) {
            const cplx   p = at(k, k), q = at(k + 1, k);
            const double r = std::sqrt(std::norm(p) + std::norm(q));
            const cplx  cs = r > 0.0 ? p / r : cplx(1.0);
            const cplx  sn = r > 0.0 ? q / r : cplx(0.0);
            rot[k - lo] = std::make_pair(cs, sn);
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

// Spectral radius of the square sparse W from the Ritz values of a Krylov
// subspace. Exact (to rounding) when krylov_dim reaches n; the outermost
// eigenvalues, the ones that matter here, converge first otherwise.
inline double spectral_radius(const sparse_matrix & W, thread_pool * pool, size_t krylov_dim = 200) {
    const size_t n = W.rows();
    size_t       m = std::min(krylov_dim, n);
    std::vector<std::vector<double> > Q(1, std::vector<double>(n));
    std::vector<double> H(m * m, 0.0);

    rng gen(1);
    for (size_t i = 0; i < n; ++i) {
        Q[0][i] = gen.normal();
    }
    const double norm0 = std::sqrt(dot(Q[0].data(), Q[0].data(), n));
    for (size_t i = 0; i < n; ++i) {
        Q[0][i] /= norm0;
    }

    for (size_t j = 0; j < m; ++j) {
        std::vector<double> v(n);
        parallel_ranges(pool, n, 64, [&](size_t r0, size_t r1) {
            for (size_t r = r0; r < r1; ++r) {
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
                std::copy(&H[r * m], &H[r * m] + j + 1, &sub[r * (j + 1)]);
            }
            H = sub;
            m = j + 1;
            break;
        }
        H[(j + 1) * m + j] = norm;
        for (size_t r = 0; r < n; ++r) {
            v[r] /= norm;
        }
        Q.push_back(v);
    }
    return hessenberg_radius(H, m);
}

// In-place Cholesky A = L L^T of a symmetric n x n matrix given by its lower
// triangle (row major). Returns false when a pivot is not safely positive.
inline bool cholesky(std::vector<double> & A, size_t n, thread_pool * pool) {
    constexpr size_t NB = 64;
    double max_diag = 0.0;
    for (size_t i = 0; i < n; ++i) {
        max_diag = std::max(max_diag, A[i * n + i]);
    }
    const double tiny = max_diag * (double) n * std::numeric_limits<double>::epsilon();

    for (size_t k0 = 0; k0 < n; k0 += NB) {
        const size_t k1 = std::min(n, k0 + NB);
        // subtract the contribution of the finished columns [0, k0)
        parallel_ranges(pool, n - k0, 16, [&](size_t a, size_t b) {
            for (size_t i = k0 + a; i < k0 + b; ++i) {
                for (size_t j = k0; j < std::min(k1, i + 1); ++j) {
                    A[i * n + j] -= dot(&A[i * n], &A[j * n], k0);
                }
            }
        });
        for (size_t j = k0; j < k1; ++j) {
            const double d = A[j * n + j] - dot(&A[j * n + k0], &A[j * n + k0], j - k0);
            if (!(d > tiny) || !std::isfinite(d)) {
                return false;
            }
            A[j * n + j] = std::sqrt(d);
            for (size_t i = j + 1; i < k1; ++i) {
                A[i * n + j] = (A[i * n + j] - dot(&A[i * n + k0], &A[j * n + k0], j - k0)) / A[j * n + j];
            }
        }
        parallel_ranges(pool, n - k1, 16, [&](size_t a, size_t b) {
            for (size_t i = k1 + a; i < k1 + b; ++i) {
                for (size_t j = k0; j < k1; ++j) {
                    A[i * n + j] = (A[i * n + j] - dot(&A[i * n + k0], &A[j * n + k0], j - k0)) / A[j * n + j];
                }
            }
        });
    }
    return true;
}

// L u = b, then L^T w = u, for the factor of cholesky()
inline void cholesky_solve(const std::vector<double> & L, size_t n, double * b) {
    for (size_t i = 0; i < n; ++i) {
        b[i] = (b[i] - dot(&L[i * n], b, i)) / L[i * n + i];
    }
    for (size_t i = n; i-- > 0;) {
        b[i] /= L[i * n + i];
        for (size_t j = 0; j < i; ++j) {
            b[j] -= b[i] * L[i * n + j];
        }
    }
}

// Normal equations of the readout: least squares needs only these sums.
struct normal_equations {
    size_t              n_res = 0, n_vocab = 0, n_rows = 0;
    std::vector<double> xtx; // [n_res, n_res], lower triangle
    std::vector<double> xty; // [n_vocab, n_res]: y is one-hot, so row k sums the x with target k

    normal_equations(size_t n, size_t v) : n_res(n), n_vocab(v), xtx(n * n, 0.0), xty(v * n, 0.0) {}

    void add(const normal_equations & o) {
        n_rows += o.n_rows;
        for (size_t i = 0; i < xtx.size(); ++i) { xtx[i] += o.xtx[i]; }
        for (size_t i = 0; i < xty.size(); ++i) { xty[i] += o.xty[i]; }
    }

    // X: [n, n_res] features, y: [n] targets
    void accumulate(const std::vector<float> & X, const std::vector<int32_t> & y, thread_pool * pool) {
        const size_t n = y.size();
        // one row per feature, so x_i . x_j over the samples is contiguous
        std::vector<float> F(n_res * n);
        for (size_t t = 0; t < n; ++t) {
            double * sum = &xty[(size_t) y[t] * n_res];
            for (size_t i = 0; i < n_res; ++i) {
                F[i * n + t] = X[t * n_res + i];
                sum[i] += X[t * n_res + i];
            }
        }
        constexpr size_t TILE = 32;
        const size_t n_tiles = (n_res + TILE - 1) / TILE;
        const std::function<void(size_t)> tile_row = [&](size_t rev) {
            const size_t ti = n_tiles - 1 - rev; // longest rows first
            for (size_t tj = 0; tj <= ti; ++tj) {
                for (size_t i = ti * TILE; i < std::min(n_res, (ti + 1) * TILE); ++i) {
                    for (size_t j = tj * TILE; j < std::min(i + 1, (tj + 1) * TILE); ++j) {
                        xtx[i * n_res + j] += dot(&F[i * n], &F[j * n], n);
                    }
                }
            }
        };
        if (pool) {
            pool->run(n_tiles, tile_row);
        } else {
            for (size_t i = 0; i < n_tiles; ++i) {
                tile_row(i);
            }
        }
        n_rows += n;
    }

    // W = (Y^T X + lambda W0) (X^T X + lambda I)^-1, [n_vocab, n_res], the
    // ridge solution pulled toward W0 (zero if null); false if singular
    bool solve(double lambda, thread_pool * pool, std::vector<float> & W, const std::vector<float> * W0 = nullptr) const {
        const size_t n = n_res;
        std::vector<double> L = xtx;
        for (size_t i = 0; i < n; ++i) {
            L[i * n + i] += lambda;
        }
        if (!cholesky(L, n, pool)) {
            return false;
        }
        W.assign(n_vocab * n, 0.0f);
        parallel_ranges(pool, n_vocab, 8, [&](size_t k0, size_t k1) {
            std::vector<double> b(n);
            for (size_t k = k0; k < k1; ++k) {
                for (size_t i = 0; i < n; ++i) {
                    b[i] = xty[k * n + i] + (W0 ? lambda * (*W0)[k * n + i] : 0.0);
                }
                cholesky_solve(L, n, b.data());
                for (size_t i = 0; i < n; ++i) {
                    W[k * n + i] = (float) b[i];
                }
            }
        });
        return true;
    }
};

//
// the network
//

enum activation : uint32_t { TANH = 0, SIGMOID = 1, LEAKY_RELU = 2 };

inline const char * activation_name(uint32_t a) {
    return a == SIGMOID ? "sigmoid" : a == LEAKY_RELU ? "leaky_relu" : "tanh";
}

struct config {
    uint32_t n_vocab          = 256;
    uint32_t n_res            = 1024;
    uint32_t n_embd           = 512;
    uint32_t n_ctx            = 2048;
    float    spectral_radius  = 0.95f;
    float    connectivity     = 0.1f;  // fraction of nonzero W_res entries (esn.sparsity)
    float    leaking_rate     = 0.3f;
    float    input_scaling    = 1.0f;
    float    feedback_scaling = 0.0f;  // 0: no W_fb
    float    noise_level      = 0.0f;  // training only: N(0, noise^2) added to the pre-activation
    uint32_t act              = TANH;
    bool     use_bias         = false;
    bool     byte_tokenizer   = true;  // false: tokenizer "no_vocab", raw token IDs
    uint32_t res_type         = TYPE_F32; // storage of W_res

    // the limits llama_hparams::validate_esn_params enforces at load, and
    // those of the storage formats
    void validate() const {
        struct need_t {
            void operator()(bool ok, const std::string & msg) const {
                if (!ok) {
                    throw std::invalid_argument(msg);
                }
            }
        } need;
        need(n_vocab > 0 && n_vocab <= (1u << 24), "vocabulary size must be in [1, 2^24]");
        need(!byte_tokenizer || n_vocab == 256,    "the byte tokenizer has 256 tokens: use vocabulary size 256 or no tokenizer");
        need(n_res  > 0 && n_res  <= (1u << 20),   "reservoir size must be in [1, 2^20]");
        need(n_embd > 0 && n_embd <= (1u << 20),   "embedding size must be in [1, 2^20]");
        need(n_ctx  > 0,                           "context length must be > 0");
        need(spectral_radius > 0.0f && spectral_radius < 1.0f,  "spectral radius must be in (0, 1)");
        need(connectivity    > 0.0f && connectivity   <= 1.0f,  "sparsity (the fraction of nonzero reservoir weights) must be in (0, 1]");
        need(leaking_rate    > 0.0f && leaking_rate   <= 1.0f,  "leaking rate must be in (0, 1]");
        need(input_scaling   > 0.0f && std::isfinite(input_scaling),       "input scaling must be > 0");
        need(feedback_scaling >= 0.0f && std::isfinite(feedback_scaling),  "feedback scaling must be >= 0");
        need(noise_level      >= 0.0f && std::isfinite(noise_level),       "noise level must be >= 0");
        need(act <= LEAKY_RELU, "unknown activation");
        need(type_supported(res_type), "the reservoir type must be f32, f16, q8_0 or q4_0");
        need(n_res % block_elems(res_type) == 0,
             std::string("a ") + type_name(res_type) + " reservoir needs a size that is a multiple of 32");
    }
};

// esn.online_learning.*: how llama_esn_update_readout adapts the model
struct online_metadata {
    bool     enabled  = false;
    uint32_t mode     = 0;     // 0 ridge, 1 RLS, 2 SGD
    float    lr       = 1e-4f;
    float    reg      = 1e-6f;
    uint32_t buf_size = 64;    // feedback samples pending at most
    float    decay    = 0.0f;
    bool     freeze   = true;
    uint32_t window   = 256;   // readout inputs kept per sequence, samples refit by ridge
};

inline float apply_activation(uint32_t act, float p) {
    switch (act) {
        case SIGMOID:    return 1.0f / (1.0f + std::exp(-p));
        case LEAKY_RELU: return p > 0.0f ? p : 0.01f * p;
        default:         return std::tanh(p);
    }
}

struct model {
    config             cfg;
    matrix             tok_embd;      // [n_vocab, n_embd]
    matrix             w_in;          // [n_res, n_embd]
    matrix             w_res;         // [n_res, n_res]
    matrix             w_fb;          // [n_vocab, n_res], or empty
    matrix             input_table;   // [n_vocab, n_res] as stored, or empty
    matrix             w_out;         // [n_vocab, n_res], temperature included
    std::vector<float> b_in, b_res;   // [n_res], or empty
    std::vector<float> norm;          // [n_res]
    std::vector<float> drive;         // [n_vocab, n_res]: d[token]
    float              temperature = 0.0f; // scale of the one-hot targets W_out is fit to; 0 = not least squares
    bool               trained     = false;
    online_metadata    online;

    // Draws every fixed weight and a random readout N(0, 0.02^2), rescales
    // W_res to cfg.spectral_radius and rounds it to cfg.res_type. Returns the
    // radius before rescaling.
    double init(uint64_t seed, thread_pool * pool) {
        cfg.validate();
        const size_t R = cfg.n_res, E = cfg.n_embd, V = cfg.n_vocab;
        rng gen(seed);
        std::vector<float> buf;
        auto fill = [&](size_t n, double scale) -> const float * {
            buf.resize(n);
            for (size_t i = 0; i < n; ++i) {
                buf[i] = (float) (gen.normal() * scale);
            }
            return buf.data();
        };
        tok_embd = matrix::make(TYPE_F32, V, E, fill(V * E, 0.02));
        w_in     = matrix::make(TYPE_F32, R, E, fill(R * E, 1.0));

        std::vector<float> res(R * R, 0.0f);
        for (size_t i = 0; i < R * R; ++i) {
            if (gen.uniform() < cfg.connectivity) {
                res[i] = (float) gen.normal();
            }
        }
        const double radius = esn::spectral_radius(sparse_matrix::from_dense(res.data(), R, R), pool);
        // a (nearly) nilpotent W_res has no radius to rescale
        if (!(radius > 1e-6)) {
            throw std::runtime_error("the reservoir has spectral radius 0: "
                                     "raise the sparsity or the reservoir size, or change the seed");
        }
        for (size_t i = 0; i < res.size(); ++i) {
            res[i] = (float) (res[i] * cfg.spectral_radius / radius);
        }
        w_res = matrix::make(cfg.res_type, R, R, res.data());

        w_fb = matrix();
        b_in.clear();
        b_res.clear();
        if (cfg.feedback_scaling > 0.0f) {
            w_fb = matrix::make(TYPE_F32, V, R, fill(V * R, 1.0));
        }
        if (cfg.use_bias) {
            b_in.assign(R, 0.0f);
            fill(R, 0.1);
            b_res.assign(buf.begin(), buf.end());
        }
        norm.assign(R, 1.0f);
        w_out       = matrix::make(TYPE_F32, V, R, fill(V * R, 0.02));
        input_table = matrix();
        temperature = 0.0f;
        trained     = false;
        build_drive();
        return radius;
    }

    // d[k] for every token: the stored input table, or llm_build_esn's
    // projection s_in W_in e_k + b_in + b_res + s_fb W_fb[k]
    void build_drive() {
        const size_t R = cfg.n_res, E = cfg.n_embd, V = cfg.n_vocab;
        drive.assign(V * R, 0.0f);
        if (!input_table.empty()) {
            for (size_t k = 0; k < V; ++k) {
                input_table.row(k, &drive[k * R]);
            }
            return;
        }
        std::vector<float> e(E), er(E), fb(R);
        for (size_t k = 0; k < V; ++k) {
            float * d = &drive[k * R];
            tok_embd.row(k, e.data());
            round_like_vec_dot(w_in.type, e.data(), E, er.data());
            w_in.mul(er.data(), d, nullptr);
            if (!w_fb.empty()) {
                w_fb.row(k, fb.data());
            }
            for (size_t i = 0; i < R; ++i) {
                if (cfg.input_scaling != 1.0f) { d[i] *= cfg.input_scaling; }
                if (!b_in.empty())             { d[i] += b_in[i]; }
                if (!b_res.empty())            { d[i] += b_res[i]; }
                if (!w_fb.empty())             { d[i] += cfg.feedback_scaling * fb[i]; }
            }
        }
    }

    // What one sequence carries from step to step.
    struct state {
        std::vector<float> x, xr, next;
        explicit state(size_t n) : x(n, 0.0f), xr(n), next(n) {}
    };

    // x <- (1 - a) x + a f(W_res round(x) + d[token] (+ noise))
    void step(state & s, int32_t token, thread_pool * pool, rng * noise = nullptr) const {
        if (token < 0 || (uint32_t) token >= cfg.n_vocab) {
            throw std::out_of_range("token " + std::to_string(token) + " is outside the vocabulary");
        }
        const size_t  R = cfg.n_res;
        const float   a = cfg.leaking_rate;
        const float * d = &drive[(size_t) token * R];
        round_like_vec_dot(w_res.type, s.x.data(), R, s.xr.data());
        w_res.mul(s.xr.data(), s.next.data(), pool);
        for (size_t i = 0; i < R; ++i) {
            float p = s.next[i] + d[i];
            if (noise) {
                p += (float) (noise->normal() * cfg.noise_level);
            }
            s.next[i] = (1.0f - a) * s.x[i] + a * apply_activation(cfg.act, p);
        }
        s.x.swap(s.next);
    }

    // What W_out reads: norm * x / rms(x).
    void features(const std::vector<float> & x, float * out) const {
        const size_t R     = cfg.n_res;
        const float  scale = 1.0f / std::sqrt(dot(x.data(), x.data(), R) / (float) R + RMS_EPS);
        for (size_t i = 0; i < R; ++i) {
            out[i] = x[i] * scale * norm[i];
        }
    }

    // logits = W_out round(f)
    void logits(const float * f, float * z, thread_pool * pool) const {
        std::vector<float> fr(cfg.n_res);
        round_like_vec_dot(w_out.type, f, cfg.n_res, fr.data());
        w_out.mul(fr.data(), z, pool);
    }

    // W_out as floats [n_vocab, n_res]
    std::vector<float> readout_floats() const {
        std::vector<float> w((size_t) cfg.n_vocab * cfg.n_res);
        for (size_t k = 0; k < cfg.n_vocab; ++k) {
            w_out.row(k, &w[k * cfg.n_res]);
        }
        return w;
    }
};

// -log softmax(beta z)[y], in bits
inline double nll_bits(const float * z, size_t n, int32_t y, double beta) {
    const double top = *std::max_element(z, z + n);
    double sum = 0.0;
    for (size_t k = 0; k < n; ++k) {
        sum += std::exp(beta * ((double) z[k] - top));
    }
    return (std::log(sum) - beta * ((double) z[y] - top)) / 0.6931471805599453;
}

//
// runtime: sequences, state, and online readout adaptation
//

enum feedback_type { FEEDBACK_CORRECTION = 0, FEEDBACK_REWARD = 1, FEEDBACK_CONFIDENCE = 2,
                     FEEDBACK_TOOL_RESULT = 3, FEEDBACK_LATENCY = 4 };

// as llama_esn_feedback_event
struct feedback_event {
    int             type;
    int32_t         seq_id;
    int32_t         pos;             // position whose logits produced the first target
    float           signal;          // reward, or confidence in [0, 1]
    const int32_t * target_tokens;   // one per position from pos on
    int32_t         n_target_tokens;
};

// as llama_esn_online_params
struct online_params {
    bool     enabled          = false;
    uint32_t update_mode      = 0;     // 0 ridge, 1 RLS, 2 SGD
    float    learning_rate    = 1e-4f; // SGD
    float    regularization   = 1e-6f; // ridge/RLS lambda > 0; SGD pull toward W0 >= 0
    float    decay_rate       = 0.0f;  // [0, 1)
    uint32_t replay_window    = 256;   // samples ridge refits on
    bool     freeze_reservoir = true;  // must be true

    static online_params from(const online_metadata & m) {
        online_params p;
        p.enabled          = m.enabled;
        p.update_mode      = m.mode;
        p.learning_rate    = m.lr;
        p.regularization   = m.reg;
        p.decay_rate       = m.decay;
        p.replay_window    = m.window;
        p.freeze_reservoir = m.freeze;
        return p;
    }
};

// Return codes, as llama_esn_submit_feedback / llama_esn_update_readout.
enum {
    ESN_ERR_INVALID     = -3, // bad arguments, or a position that cannot be trained on
    ESN_ERR_NOT_ADAPTIVE = -4, // the context has no adapter
    ESN_ERR_BUFFER_FULL = -5, // the batch exceeds the pending feedback buffer
    ESN_ERR_NO_SCALE    = -6, // least squares needs esn.output_temperature
    ESN_ERR_NEGATIVE    = -7, // negative weights need SGD
    ESN_ERR_SINGULAR    = -9, // the solve is numerically singular; nothing changed
};

// A model running any number of sequences, each with its own state and
// position. Like llama.cpp's recurrent memory, a sequence can be cleared or
// copied as a whole but not rewound to a position.
//
// With adaptation (the model's esn.online_learning metadata, or a config
// given to the constructor), every decode records the readout input of its
// position, and feedback naming recorded positions trains a context-owned
// copy of W_out, as llama_esn_* does (see src/llama-esn.h for the
// objectives): the model itself is never modified.
class context {
public:
    explicit context(const model & m, int n_threads = 1, const online_metadata * adaptation = nullptr)
        : m_(m), pool_(new thread_pool(n_threads)), z_(m.cfg.n_vocab), f_(m.cfg.n_res) {
        const online_metadata & a = adaptation ? *adaptation : m.online;
        adaptive_     = a.enabled;
        recorded_cap_ = std::max<uint32_t>(1, a.window);
        pending_cap_  = std::max<uint32_t>(1, a.buf_size);
    }

    ~context() { delete pool_; }

    const model & get_model() const { return m_; }

    // Feeds token at the sequence's next position; returns the logits there.
    const std::vector<float> & decode(int32_t seq, int32_t token) {
        seq_data & s = seq_get(seq);
        m_.step(s.st, token, pool_);
        m_.features(s.st.x, f_.data());
        if (active_) {
            parallel_ranges(pool_, m_.cfg.n_vocab, 64, [&](size_t k0, size_t k1) {
                for (size_t k = k0; k < k1; ++k) {
                    z_[k] = dot(&w_[k * m_.cfg.n_res], f_.data(), m_.cfg.n_res);
                }
            });
        } else {
            m_.logits(f_.data(), z_.data(), pool_);
        }
        record(seq, s.n_pos, f_.data());
        ++s.n_pos;
        return z_;
    }

    // Several sequences at once, in parallel: tokens[i] goes to seqs[i]; a
    // sequence's tokens are fed in the order given. Returns the logits of
    // every token, [tokens.size()][n_vocab].
    std::vector<float> decode_batch(const std::vector<int32_t> & seqs, const std::vector<int32_t> & tokens) {
        if (seqs.size() != tokens.size()) {
            throw std::invalid_argument("decode_batch: one sequence id per token");
        }
        const size_t V = m_.cfg.n_vocab, R = m_.cfg.n_res;
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (tokens[i] < 0 || (uint32_t) tokens[i] >= V) {
                throw std::out_of_range("token " + std::to_string(tokens[i]) + " is outside the vocabulary");
            }
        }
        std::map<int32_t, std::vector<size_t> > by_seq;
        for (size_t i = 0; i < seqs.size(); ++i) {
            seq_get(seqs[i]);
            by_seq[seqs[i]].push_back(i);
        }
        std::vector<std::pair<int32_t, std::vector<size_t> > > groups(by_seq.begin(), by_seq.end());
        std::vector<float> out(tokens.size() * V), feats(tokens.size() * R);
        std::vector<int32_t> pos(tokens.size());
        pool_->run(groups.size(), [&](size_t g) {
            seq_data & s = seqs_.find(groups[g].first)->second; // no insertion while running
            for (size_t j = 0; j < groups[g].second.size(); ++j) {
                const size_t i = groups[g].second[j];
                m_.step(s.st, tokens[i], nullptr);
                m_.features(s.st.x, &feats[i * R]);
                pos[i] = s.n_pos++;
                if (active_) {
                    for (size_t k = 0; k < V; ++k) {
                        out[i * V + k] = dot(&w_[k * R], &feats[i * R], R);
                    }
                } else {
                    m_.logits(&feats[i * R], &out[i * V], nullptr);
                }
            }
        });
        for (size_t i = 0; i < tokens.size(); ++i) {
            record(seqs[i], pos[i], &feats[i * R]);
        }
        return out;
    }

    // newest position of the sequence, -1 if it is empty
    int32_t pos_max(int32_t seq) const {
        std::map<int32_t, seq_data>::const_iterator it = seqs_.find(seq);
        return it == seqs_.end() ? -1 : it->second.n_pos - 1;
    }

    void seq_rm(int32_t seq) {
        seqs_.erase(seq);
        bump(seq);
    }

    void clear() {
        for (std::map<int32_t, seq_data>::iterator it = seqs_.begin(); it != seqs_.end(); ++it) {
            bump(it->first);
        }
        seqs_.clear();
    }

    void seq_cp(int32_t src, int32_t dst) {
        if (src == dst) {
            return;
        }
        std::map<int32_t, seq_data>::iterator it = seqs_.find(src);
        if (it == seqs_.end()) {
            seq_rm(dst);
            return;
        }
        seqs_.erase(dst);
        seqs_.insert(std::make_pair(dst, it->second));
        bump(dst);
    }

    // The state of every sequence (or of one), as bytes. Loading replaces
    // the content of the sequences it names (all of them for state_set), so
    // their recorded readout inputs no longer apply.
    std::string state_get() const { return serialize(nullptr); }

    std::string seq_state_get(int32_t seq) const { return serialize(&seq); }

    void state_set(const std::string & bytes) {
        std::map<int32_t, seq_data> loaded = deserialize(bytes, nullptr);
        clear();
        seqs_ = loaded;
        for (std::map<int32_t, seq_data>::iterator it = seqs_.begin(); it != seqs_.end(); ++it) {
            bump(it->first);
        }
    }

    void seq_state_set(int32_t seq, const std::string & bytes) {
        std::map<int32_t, seq_data> loaded = deserialize(bytes, &seq);
        seqs_.erase(seq);
        if (!loaded.empty()) {
            seqs_.insert(std::make_pair(seq, loaded.begin()->second));
        }
        bump(seq);
    }

    //
    // online adaptation
    //

    bool adaptive() const { return adaptive_; }

    // the adapted readout [n_vocab, n_res], or nullptr while W_out is in use
    const float * readout() const { return active_ ? w_.data() : nullptr; }

    size_t n_pending() const { return pending_.size(); }

    int32_t submit_feedback(const feedback_event * events, int32_t n_events) {
        if (!adaptive_) {
            return ESN_ERR_NOT_ADAPTIVE;
        }
        if (n_events < 0 || (n_events > 0 && events == nullptr)) {
            return ESN_ERR_INVALID;
        }
        // validate everything before taking anything: a batch is all or nothing
        std::vector<sample> fresh;
        for (int32_t e = 0; e < n_events; ++e) {
            const feedback_event & ev = events[e];
            float weight = 1.0f;
            switch (ev.type) {
                case FEEDBACK_CORRECTION:
                case FEEDBACK_TOOL_RESULT:
                    break;
                case FEEDBACK_REWARD:
                    if (!std::isfinite(ev.signal)) {
                        return error(ESN_ERR_INVALID, "event " + std::to_string(e) + ": the reward is not finite");
                    }
                    weight = ev.signal;
                    break;
                case FEEDBACK_CONFIDENCE:
                    if (!(ev.signal >= 0.0f && ev.signal <= 1.0f)) {
                        return error(ESN_ERR_INVALID, "event " + std::to_string(e) + ": confidence must be in [0, 1]");
                    }
                    weight = ev.signal;
                    break;
                case FEEDBACK_LATENCY:
                    return error(ESN_ERR_INVALID, "event " + std::to_string(e) +
                                 ": latency carries no token target and does not depend on the readout");
                default:
                    return error(ESN_ERR_INVALID, "event " + std::to_string(e) + ": unknown feedback type");
            }
            if (ev.n_target_tokens <= 0 || ev.target_tokens == nullptr) {
                return error(ESN_ERR_INVALID, "event " + std::to_string(e) + ": target tokens are required");
            }
            for (int32_t k = 0; k < ev.n_target_tokens; ++k) {
                const int32_t tok = ev.target_tokens[k];
                if (tok < 0 || (uint32_t) tok >= m_.cfg.n_vocab) {
                    return error(ESN_ERR_INVALID, "event " + std::to_string(e) + ": target token out of range");
                }
                const std::vector<float> * x = find(ev.seq_id, ev.pos + k);
                if (x == nullptr) {
                    return error(ESN_ERR_INVALID, "event " + std::to_string(e) + ": nothing recorded for seq " +
                                 std::to_string(ev.seq_id) + " pos " + std::to_string(ev.pos + k) +
                                 " (not decoded, cleared, replaced, or older than the replay window)");
                }
                if (pending_.size() + fresh.size() >= pending_cap_) {
                    return error(ESN_ERR_BUFFER_FULL, "the batch exceeds the feedback buffer; update the readout first");
                }
                sample s;
                s.x      = *x;
                s.token  = tok;
                s.weight = weight;
                fresh.push_back(s);
            }
        }
        for (size_t i = 0; i < fresh.size(); ++i) {
            pending_.push_back(fresh[i]);
        }
        pending_events_ += n_events;
        return 0;
    }

    // Trains the readout on the pending samples. Returns the number of
    // events consumed, 0 if disabled or nothing is pending, or an ESN_ERR_*.
    int32_t update_readout(const online_params & p) {
        if (!adaptive_) {
            return ESN_ERR_NOT_ADAPTIVE;
        }
        if (!p.enabled) {
            return 0;
        }
        const bool finite = std::isfinite(p.learning_rate) && std::isfinite(p.regularization) && std::isfinite(p.decay_rate);
        if (!finite || p.update_mode > 2 || !p.freeze_reservoir || p.replay_window == 0 ||
            p.decay_rate < 0.0f || p.decay_rate >= 1.0f || p.regularization < 0.0f ||
            (p.update_mode != 2 && p.regularization <= 0.0f) ||
            (p.update_mode == 2 && p.learning_rate <= 0.0f)) {
            return error(ESN_ERR_INVALID, "invalid online parameters");
        }
        if (pending_.empty()) {
            return 0;
        }
        const float temperature = m_.temperature;
        if (p.update_mode != 2) {
            if (!(temperature > 0.0f)) {
                return error(ESN_ERR_NO_SCALE, "least-squares updates need the scale the readout was fit to "
                                               "(esn.output_temperature); use SGD");
            }
            bool negative = false;
            for (size_t i = 0; i < pending_.size(); ++i) {
                negative = negative || pending_[i].weight < 0.0f;
            }
            if (p.update_mode == 0) {
                const size_t n_hist = std::min<size_t>(history_.size(),
                        p.replay_window > pending_.size() ? p.replay_window - pending_.size() : 0);
                for (size_t i = history_.size() - n_hist; i < history_.size(); ++i) {
                    negative = negative || history_[i].weight < 0.0f;
                }
            }
            if (negative) {
                return error(ESN_ERR_NEGATIVE, "negative-reward samples have no least-squares target; use SGD");
            }
        }
        if (w0_.empty()) {
            w0_ = m_.readout_floats();
            w_  = w0_;
        }
        bool ok = true;
        switch (p.update_mode) {
            case 0: ok = update_ridge(p.regularization, p.decay_rate, p.replay_window, temperature); break;
            case 1: ok = update_rls(p.regularization, p.decay_rate, temperature);                     break;
            default:     update_sgd(p.learning_rate, p.regularization);                               break;
        }
        if (!ok) {
            return error(ESN_ERR_SINGULAR, "the least-squares solve is numerically singular; raise the regularization");
        }
        last_mode_ = (int) p.update_mode;
        active_    = true;
        for (size_t i = 0; i < pending_.size(); ++i) {
            history_.push_back(pending_[i]);
        }
        while (history_.size() > p.replay_window) {
            history_.pop_front();
        }
        pending_.clear();
        const int32_t consumed = pending_events_;
        pending_events_ = 0;
        return consumed;
    }

    // back to the model's W_out; recorded readout inputs are kept
    void reset_adaptation() {
        pending_.clear();
        pending_events_ = 0;
        history_.clear();
        std::vector<double>().swap(rls_p_);
        last_mode_ = -1;
        active_    = false;
        w_         = w0_;
    }

    // the message of the last error code returned
    const std::string & last_error() const { return last_error_; }

private:
    struct seq_data {
        model::state st;
        int32_t      n_pos;
        explicit seq_data(size_t n) : st(n), n_pos(0) {}
    };

    struct sample {
        std::vector<float> x;
        int32_t            token;
        float              weight;
    };

    struct recording {
        uint64_t epoch;
        std::deque<std::pair<int32_t, std::vector<float> > > q; // ascending positions
        recording() : epoch(0) {}
    };

    const model &                    m_;
    thread_pool *                    pool_;
    std::map<int32_t, seq_data>      seqs_;
    std::map<int32_t, uint64_t>      epoch_;
    std::vector<float>               z_, f_;

    bool                             adaptive_ = false;
    size_t                           recorded_cap_, pending_cap_;
    std::map<int32_t, recording>     recorded_;
    std::vector<sample>              pending_;
    int32_t                          pending_events_ = 0;
    std::deque<sample>               history_;
    std::vector<float>               w0_, w_;
    bool                             active_ = false;
    std::vector<double>              rls_p_;
    float                            rls_lambda_ = 0.0f;
    int                              last_mode_  = -1;
    std::string                      last_error_;

public:
    context(const context &) = delete;
    context & operator=(const context &) = delete;

private:

    int32_t error(int32_t code, const std::string & msg) {
        last_error_ = msg;
        return code;
    }

    seq_data & seq_get(int32_t seq) {
        std::map<int32_t, seq_data>::iterator it = seqs_.find(seq);
        if (it == seqs_.end()) {
            it = seqs_.insert(std::make_pair(seq, seq_data(m_.cfg.n_res))).first;
        }
        return it->second;
    }

    // the sequence's content was replaced: what was recorded no longer applies
    void bump(int32_t seq) {
        ++epoch_[seq];
        recorded_.erase(seq);
    }

    void record(int32_t seq, int32_t pos, const float * f) {
        if (!adaptive_) {
            return;
        }
        recording & rec = recorded_[seq];
        const uint64_t epoch = epoch_[seq];
        if (rec.epoch != epoch) {
            rec.q.clear();
            rec.epoch = epoch;
        }
        while (!rec.q.empty() && rec.q.back().first >= pos) {
            rec.q.pop_back();
        }
        rec.q.push_back(std::make_pair(pos, std::vector<float>(f, f + m_.cfg.n_res)));
        while (rec.q.size() > recorded_cap_) {
            rec.q.pop_front();
        }
    }

    const std::vector<float> * find(int32_t seq, int32_t pos) const {
        if (pos < 0 || pos > pos_max(seq)) {
            return nullptr;
        }
        std::map<int32_t, recording>::const_iterator it = recorded_.find(seq);
        std::map<int32_t, uint64_t>::const_iterator  ep = epoch_.find(seq);
        if (it == recorded_.end() || it->second.epoch != (ep == epoch_.end() ? 0 : ep->second)) {
            return nullptr;
        }
        const std::deque<std::pair<int32_t, std::vector<float> > > & q = it->second.q;
        for (size_t i = 0; i < q.size(); ++i) {
            if (q[i].first == pos) {
                return &q[i].second;
            }
        }
        return nullptr;
    }

    // ridge from W0 on the newest `window` samples of history + pending:
    // W = W0 + E^T (S S^T + lambda I)^-1 S, with S_i = sqrt(w_i) x_i and
    // E_i = sqrt(w_i) (T y_i - W0 x_i) (the Woodbury form: an n x n solve)
    bool update_ridge(float lambda, float decay, uint32_t window, float temperature) {
        std::vector<const sample *> set;
        for (size_t i = 0; i < history_.size(); ++i) { set.push_back(&history_[i]); }
        for (size_t i = 0; i < pending_.size(); ++i) { set.push_back(&pending_[i]); }
        if (set.size() > window) {
            set.erase(set.begin(), set.end() - window);
        }
        const size_t n = set.size(), R = m_.cfg.n_res, V = m_.cfg.n_vocab;
        std::vector<float> S(n * R), sw(n);
        for (size_t i = 0; i < n; ++i) {
            sw[i] = (float) std::sqrt((double) set[i]->weight * std::pow(1.0 - (double) decay, (double) (n - 1 - i)));
            for (size_t r = 0; r < R; ++r) {
                S[i * R + r] = sw[i] * set[i]->x[r];
            }
        }
        std::vector<double> G(n * n);
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j <= i; ++j) {
                double g = 0.0;
                for (size_t r = 0; r < R; ++r) {
                    g += (double) S[i * R + r] * S[j * R + r];
                }
                G[i * n + j] = g + (i == j ? (double) lambda : 0.0);
            }
        }
        // pivots below 1e-12 of their diagonal are rounding noise
        for (size_t j = 0; j < n; ++j) {
            const double diag = G[j * n + j];
            double d = diag;
            for (size_t k = 0; k < j; ++k) {
                d -= G[j * n + k] * G[j * n + k];
            }
            if (!(d > 1e-12 * diag) || !std::isfinite(d)) {
                return false;
            }
            d = std::sqrt(d);
            G[j * n + j] = d;
            for (size_t i = j + 1; i < n; ++i) {
                double s = G[i * n + j];
                for (size_t k = 0; k < j; ++k) {
                    s -= G[i * n + k] * G[j * n + k];
                }
                G[i * n + j] = s / d;
            }
        }
        parallel_ranges(pool_, V, 16, [&](size_t v0, size_t v1) {
            std::vector<double> a(n);
            for (size_t v = v0; v < v1; ++v) {
                const float * w0v = &w0_[v * R];
                for (size_t i = 0; i < n; ++i) {
                    const double target = set[i]->token == (int32_t) v ? (double) sw[i] * temperature : 0.0;
                    a[i] = target - dot(w0v, &S[i * R], R);
                }
                cholesky_solve(G, n, a.data());
                float * wv = &w_[v * R];
                std::copy(w0v, w0v + R, wv);
                for (size_t i = 0; i < n; ++i) {
                    const float c = (float) a[i];
                    for (size_t r = 0; r < R; ++r) {
                        wv[r] += c * S[i * R + r];
                    }
                }
            }
        });
        return true;
    }

    // recursive least squares from the current W, forgetting by 1 - decay;
    // P restarts at I / lambda when lambda changes or another mode moved W
    bool update_rls(float lambda, float decay, float temperature) {
        const size_t R = m_.cfg.n_res, V = m_.cfg.n_vocab;
        const std::vector<float>  w_saved      = w_;
        const std::vector<double> p_saved      = rls_p_;
        const float               lambda_saved = rls_lambda_;
        if (rls_p_.empty() || rls_lambda_ != lambda || last_mode_ != 1) {
            rls_p_.assign(R * R, 0.0);
            for (size_t r = 0; r < R; ++r) {
                rls_p_[r * R + r] = 1.0 / lambda;
            }
            rls_lambda_ = lambda;
        }
        const double f = 1.0 - (double) decay;
        std::vector<double> g(R);
        std::vector<float>  k(R);
        for (size_t si = 0; si < pending_.size(); ++si) {
            const sample & s = pending_[si];
            if (s.weight <= 0.0f) {
                continue;
            }
            const float * x = s.x.data();
            parallel_ranges(pool_, R, 64, [&](size_t i0, size_t i1) {
                for (size_t i = i0; i < i1; ++i) {
                    g[i] = dot(&rls_p_[i * R], x, R);
                }
            });
            const double xg    = dot(g.data(), x, R);
            const double denom = f / s.weight + xg;
            if (!(xg >= 0.0) || !std::isfinite(denom)) { // P lost positive definiteness to rounding
                w_          = w_saved;
                rls_p_      = p_saved;
                rls_lambda_ = lambda_saved;
                return false;
            }
            for (size_t i = 0; i < R; ++i) {
                k[i] = (float) (g[i] / denom);
            }
            parallel_ranges(pool_, V, 16, [&](size_t v0, size_t v1) {
                for (size_t v = v0; v < v1; ++v) {
                    float * wv = &w_[v * R];
                    const float e = (s.token == (int32_t) v ? temperature : 0.0f) - dot(wv, x, R);
                    for (size_t r = 0; r < R; ++r) {
                        wv[r] += e * k[r];
                    }
                }
            });
            parallel_ranges(pool_, R, 64, [&](size_t i0, size_t i1) {
                for (size_t i = i0; i < i1; ++i) {
                    double * pi = &rls_p_[i * R];
                    const double ki = g[i] / denom;
                    for (size_t j = 0; j < R; ++j) {
                        pi[j] = (pi[j] - ki * g[j]) / f;
                    }
                }
            });
        }
        return true;
    }

    // one weighted cross-entropy step per sample, then a pull toward W0
    void update_sgd(float lr, float reg) {
        const size_t R = m_.cfg.n_res, V = m_.cfg.n_vocab;
        std::vector<float> z(V);
        for (size_t si = 0; si < pending_.size(); ++si) {
            const sample & s = pending_[si];
            const float * x = s.x.data();
            parallel_ranges(pool_, V, 64, [&](size_t v0, size_t v1) {
                for (size_t v = v0; v < v1; ++v) {
                    z[v] = dot(&w_[v * R], x, R);
                }
            });
            const float zmax = *std::max_element(z.begin(), z.end());
            double sum = 0.0;
            for (size_t v = 0; v < V; ++v) {
                sum += std::exp((double) (z[v] - zmax));
            }
            parallel_ranges(pool_, V, 64, [&](size_t v0, size_t v1) {
                for (size_t v = v0; v < v1; ++v) {
                    const double prob = std::exp((double) (z[v] - zmax)) / sum;
                    const float  c    = (float) (lr * s.weight * ((s.token == (int32_t) v ? 1.0 : 0.0) - prob));
                    float * wv = &w_[v * R];
                    if (reg > 0.0f) {
                        const float * w0v = &w0_[v * R];
                        const float shrink = lr * reg;
                        for (size_t r = 0; r < R; ++r) {
                            wv[r] -= shrink * (wv[r] - w0v[r]);
                        }
                    }
                    for (size_t r = 0; r < R; ++r) {
                        wv[r] += c * x[r];
                    }
                }
            });
        }
    }

    // "ESNS", version, n_res, n_seqs, then per sequence: id, positions, x
    std::string serialize(const int32_t * only) const {
        std::string out("ESNS");
        auto u32 = [&](uint32_t v) {
            for (int i = 0; i < 4; ++i) {
                out.push_back((char) (v >> (8 * i)));
            }
        };
        std::vector<const std::pair<const int32_t, seq_data> *> list;
        for (std::map<int32_t, seq_data>::const_iterator it = seqs_.begin(); it != seqs_.end(); ++it) {
            if (only == nullptr || it->first == *only) {
                list.push_back(&*it);
            }
        }
        u32(1);
        u32(m_.cfg.n_res);
        u32((uint32_t) list.size());
        for (size_t i = 0; i < list.size(); ++i) {
            u32((uint32_t) list[i]->first);
            u32((uint32_t) list[i]->second.n_pos);
            for (size_t r = 0; r < m_.cfg.n_res; ++r) {
                uint8_t b[4];
                put_f32(b, list[i]->second.st.x[r]);
                out.append((const char *) b, 4);
            }
        }
        return out;
    }

    std::map<int32_t, seq_data> deserialize(const std::string & in, const int32_t * only) const {
        size_t at = 0;
        auto u32 = [&]() -> uint32_t {
            if (in.size() - at < 4) {
                throw std::runtime_error("state: truncated");
            }
            uint32_t v = 0;
            for (int i = 0; i < 4; ++i) {
                v |= (uint32_t) (uint8_t) in[at + i] << (8 * i);
            }
            at += 4;
            return v;
        };
        if (in.size() < 4 || in.compare(0, 4, "ESNS") != 0) {
            throw std::runtime_error("state: not an ESN state");
        }
        at = 4;
        if (u32() != 1) {
            throw std::runtime_error("state: unknown version");
        }
        if (u32() != m_.cfg.n_res) {
            throw std::runtime_error("state: it belongs to a model with another reservoir size");
        }
        const uint32_t n = u32();
        if (only ? n > 1 : (uint64_t) n * (8 + 4ull * m_.cfg.n_res) > in.size()) {
            throw std::runtime_error("state: bad sequence count");
        }
        std::map<int32_t, seq_data> out;
        for (uint32_t i = 0; i < n; ++i) {
            const int32_t id    = (int32_t) u32();
            const int32_t n_pos = (int32_t) u32();
            if (n_pos < 0 || out.count(id)) {
                throw std::runtime_error("state: bad sequence entry");
            }
            seq_data s(m_.cfg.n_res);
            s.n_pos = n_pos;
            if ((in.size() - at) / 4 < m_.cfg.n_res) {
                throw std::runtime_error("state: truncated");
            }
            for (size_t r = 0; r < m_.cfg.n_res; ++r, at += 4) {
                s.st.x[r] = get_f32((const uint8_t *) in.data() + at);
                if (!std::isfinite(s.st.x[r])) {
                    throw std::runtime_error("state: bad values");
                }
            }
            out.insert(std::make_pair(only ? *only : id, s));
        }
        if (at != in.size()) {
            throw std::runtime_error("state: trailing bytes");
        }
        return out;
    }
};

struct eval_result {
    size_t n        = 0;
    double bits     = 0.0; // per token
    double accuracy = 0.0;
};

// Next-token prediction over one uninterrupted sequence.
inline eval_result evaluate(const model & m, const std::vector<int32_t> & tokens, int n_threads = 1) {
    if (tokens.size() < 2) {
        throw std::invalid_argument("evaluation needs at least 2 tokens");
    }
    context     ctx(m, n_threads);
    eval_result r;
    for (size_t t = 0; t + 1 < tokens.size(); ++t) {
        const std::vector<float> & z = ctx.decode(0, tokens[t]);
        r.bits     += nll_bits(z.data(), z.size(), tokens[t + 1], 1.0);
        r.accuracy += std::max_element(z.begin(), z.end()) - z.begin() == tokens[t + 1];
        ++r.n;
    }
    r.bits     /= (double) r.n;
    r.accuracy /= (double) r.n;
    return r;
}

inline std::vector<int32_t> bytes_to_tokens(const std::vector<uint8_t> & b) {
    return std::vector<int32_t>(b.begin(), b.end());
}

//
// training
//

struct train_params {
    size_t              seq_len       = 512; // the tokens are cut into sequences this long
    double              val_fraction  = 0.1; // of the sequences, from the end, held out
    size_t              washout       = 0;   // steps per sequence that are not trained on
    size_t              max_sequences = 0;   // 0: all
    std::vector<double> lambdas;             // ridge penalties to choose from on held-out data
    bool                calibrate     = true; // fit the logit scale on held-out data
    uint64_t            seed          = 42;  // noise
    bool                verbose       = true;

    train_params() {
        const double grid[] = { 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000 };
        lambdas.assign(grid, grid + 7);
    }
};

struct online_train_params {
    bool   rls               = true;  // false: SGD
    double forgetting_factor = 1.0;   // RLS, (0, 1]
    double reg               = 1e-6;  // RLS: P starts at I / reg
    double learning_rate     = 1e-4;  // SGD
    double weight_decay      = 0.0;   // SGD: decay toward 0
};

struct train_result {
    double lambda      = 0.0;
    double val_bits    = 0.0;
    double val_acc     = 0.0;
    size_t n_train     = 0; // samples trained on
};

namespace detail {

struct sequences {
    size_t n_seq = 0, n_val = 0;
};

inline sequences split(size_t n_tokens, const train_params & p) {
    if (p.seq_len < 1 || !(p.val_fraction >= 0.0 && p.val_fraction < 1.0) || p.washout >= p.seq_len) {
        throw std::invalid_argument("need a sequence length >= 1, a washout shorter than it, and a held-out fraction in [0, 1)");
    }
    sequences s;
    s.n_seq = n_tokens == 0 ? 0 : (n_tokens - 1) / p.seq_len; // each needs one token after it
    if (p.max_sequences) {
        s.n_seq = std::min(s.n_seq, p.max_sequences);
    }
    const size_t need = p.val_fraction > 0.0 ? 2 : 1;
    if (s.n_seq < need) {
        throw std::invalid_argument("the training data is too short: it must hold at least " + std::to_string(need) +
                                    " sequence(s) (" + std::to_string(need * p.seq_len + 1) + " tokens at this sequence length)");
    }
    if (p.val_fraction > 0.0) {
        s.n_val = std::min(s.n_seq - 1, std::max<size_t>(1, (size_t) std::llround((double) s.n_seq * p.val_fraction)));
    }
    return s;
}

// Features [rows, R] and targets of sequences [s0, s1), washout dropped.
// Noise is drawn per sequence from (seed, index), so it does not depend on
// the thread count.
inline void collect(const model & m, const std::vector<int32_t> & tokens, const train_params & p, size_t s0, size_t s1,
                    std::vector<float> & X, std::vector<int32_t> & y, thread_pool * pool) {
    const size_t R = m.cfg.n_res, per = p.seq_len - p.washout;
    X.resize((s1 - s0) * per * R);
    y.resize((s1 - s0) * per);
    const std::function<void(size_t)> one = [&](size_t i) {
        model::state st(R);
        rng noise(p.seed ^ (0x5851f42d4c957f2dull * (s0 + i + 1)));
        for (size_t t = 0; t < p.seq_len; ++t) {
            const size_t pos = (s0 + i) * p.seq_len + t;
            m.step(st, tokens[pos], nullptr, m.cfg.noise_level > 0.0f ? &noise : nullptr);
            if (t >= p.washout) {
                const size_t row = i * per + t - p.washout;
                m.features(st.x, &X[row * R]);
                y[row] = tokens[pos + 1];
            }
        }
    };
    if (pool) {
        pool->run(s1 - s0, one);
    } else {
        for (size_t i = 0; i < s1 - s0; ++i) {
            one(i);
        }
    }
}

// A fixed number of sequences per batch, so sums do not depend on threads.
inline size_t batch_sequences(const model & m, const train_params & p) {
    return std::max<size_t>(1, std::min<size_t>(8192, (size_t(1) << 26) / m.cfg.n_res) / p.seq_len);
}

// mean bits of softmax(beta z) over val, z [n, V]
inline double mean_bits(const std::vector<float> & z, const std::vector<int32_t> & y, size_t V, double beta, thread_pool * pool) {
    std::vector<double> part((y.size() + 1023) / 1024, 0.0);
    const std::function<void(size_t)> block = [&](size_t b) {
        for (size_t t = b * 1024; t < std::min(y.size(), (b + 1) * 1024); ++t) {
            part[b] += nll_bits(&z[t * V], V, y[t], beta);
        }
    };
    if (pool) {
        pool->run(part.size(), block);
    } else {
        for (size_t b = 0; b < part.size(); ++b) {
            block(b);
        }
    }
    double sum = 0.0;
    for (size_t b = 0; b < part.size(); ++b) {
        sum += part[b];
    }
    return sum / (double) y.size();
}

// Least squares on one-hot targets gives probabilities, not logits. The loss
// is convex in the scale that turns one into the other, so a golden-section
// search over log(scale) finds its minimum.
inline double fit_temperature(const std::vector<float> & z, const std::vector<int32_t> & y, size_t V, thread_pool * pool) {
    const double g  = 0.6180339887498949;
    double lo = std::log(1e-2), hi = std::log(1e4);
    double a  = hi - g * (hi - lo), b = lo + g * (hi - lo);
    double fa = mean_bits(z, y, V, std::exp(a), pool), fb = mean_bits(z, y, V, std::exp(b), pool);
    for (int i = 0; i < 40; ++i) {
        if (fa < fb) {
            hi = b; b = a; fb = fa;
            a  = hi - g * (hi - lo);
            fa = mean_bits(z, y, V, std::exp(a), pool);
        } else {
            lo = a; a = b; fa = fb;
            b  = lo + g * (hi - lo);
            fb = mean_bits(z, y, V, std::exp(b), pool);
        }
    }
    return std::exp(0.5 * (lo + hi));
}

inline double accuracy(const std::vector<float> & z, const std::vector<int32_t> & y, size_t V) {
    size_t hits = 0;
    for (size_t t = 0; t < y.size(); ++t) {
        hits += std::max_element(&z[t * V], &z[t * V] + V) - &z[t * V] == y[t];
    }
    return (double) hits / (double) y.size();
}

} // namespace detail

inline void check_tokens(const model & m, const std::vector<int32_t> & tokens) {
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] < 0 || (uint32_t) tokens[i] >= m.cfg.n_vocab) {
            throw std::invalid_argument("token " + std::to_string(tokens[i]) + " at " + std::to_string(i) +
                                        " is outside the vocabulary");
        }
    }
}

// Fits W_out by ridge regression. Each sequence starts from the zero state
// and every step after the washout is a sample. The ridge penalty (when there
// are several) and the softmax temperature are chosen on held-out sequences,
// then W_out is refit on all of them.
inline train_result train(model & m, const std::vector<int32_t> & tokens, const train_params & p, thread_pool * pool) {
    check_tokens(m, tokens);
    if (p.lambdas.empty()) {
        throw std::invalid_argument("need at least one ridge penalty");
    }
    for (size_t i = 0; i < p.lambdas.size(); ++i) {
        if (!(p.lambdas[i] > 0.0) || !std::isfinite(p.lambdas[i])) {
            throw std::invalid_argument("every ridge penalty must be finite and > 0");
        }
    }
    const detail::sequences sp = detail::split(tokens.size(), p);
    if (sp.n_val == 0 && (p.lambdas.size() > 1 || p.calibrate)) {
        throw std::invalid_argument("choosing among ridge penalties or calibrating the temperature needs held-out "
                                    "data: give a held-out fraction > 0, or one penalty and no calibration");
    }
    const size_t R = m.cfg.n_res, V = m.cfg.n_vocab, batch = detail::batch_sequences(m, p);
    const size_t n_fit = sp.n_seq - sp.n_val;

    std::vector<float>   X;
    std::vector<int32_t> y;
    normal_equations fit(R, V), val(R, V);
    for (size_t s = 0; s < n_fit; s += batch) {
        detail::collect(m, tokens, p, s, std::min(n_fit, s + batch), X, y, pool);
        fit.accumulate(X, y, pool);
        if (p.verbose) {
            fprintf(stderr, "\r  states: %zu / %zu", fit.n_rows, n_fit * (p.seq_len - p.washout));
        }
    }
    if (p.verbose) {
        fprintf(stderr, "\n");
    }

    train_result best;
    double best_temperature = 1.0;
    best.lambda = p.lambdas[0];
    if (sp.n_val) {
        if (p.verbose) {
            fprintf(stderr, "  %10s %12s %12s %10s\n", "lambda", "bits/token", "temperature", "accuracy");
        }
        struct candidate {
            double             lambda;
            std::vector<float> w, z;
        };
        std::vector<candidate> cands;
        for (size_t i = 0; i < p.lambdas.size(); ++i) {
            candidate c;
            c.lambda = p.lambdas[i];
            if (fit.solve(c.lambda, pool, c.w)) {
                cands.push_back(c);
            } else if (p.verbose) {
                fprintf(stderr, "  %10.3g  X^T X + lambda I is numerically singular: rejected\n", c.lambda);
            }
        }
        if (cands.empty()) {
            throw std::runtime_error("every ridge penalty leaves the normal equations singular: use larger ones");
        }
        std::vector<int32_t> val_y;
        for (size_t s = n_fit; s < sp.n_seq; s += batch) {
            detail::collect(m, tokens, p, s, std::min(sp.n_seq, s + batch), X, y, pool);
            val.accumulate(X, y, pool);
            for (size_t ci = 0; ci < cands.size(); ++ci) {
                candidate & c = cands[ci];
                const size_t base = c.z.size();
                c.z.resize(base + y.size() * V);
                parallel_ranges(pool, y.size(), 64, [&](size_t t0, size_t t1) {
                    for (size_t t = t0; t < t1; ++t) {
                        for (size_t k = 0; k < V; ++k) {
                            c.z[base + t * V + k] = dot(&c.w[k * R], &X[t * R], R);
                        }
                    }
                });
            }
            val_y.insert(val_y.end(), y.begin(), y.end());
        }
        best.val_bits = std::numeric_limits<double>::infinity();
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            const candidate & c = cands[ci];
            const double temperature = p.calibrate ? detail::fit_temperature(c.z, val_y, V, pool) : 1.0;
            const double bits        = detail::mean_bits(c.z, val_y, V, temperature, pool);
            const double acc         = detail::accuracy(c.z, val_y, V);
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
    }

    std::vector<float> w;
    if (!fit.solve(best.lambda, pool, w)) {
        throw std::runtime_error("the least-squares solve is numerically singular at this ridge penalty: use a larger one");
    }
    m.temperature = (float) best_temperature;
    for (size_t i = 0; i < w.size(); ++i) {
        w[i] *= m.temperature;
    }
    m.w_out   = matrix::make(TYPE_F32, V, R, w.data());
    m.trained = true;
    best.n_train = fit.n_rows;
    return best;
}

// Fits W_out one sample at a time, from the readout init() drew, over the
// training sequences in order: RLS (the ridge solution pulled toward the
// initial W_out, with forgetting) or SGD on cross-entropy. An RLS readout is
// fit to one-hot targets, so its temperature is then calibrated on the
// held-out sequences, as for train(); an SGD readout's outputs are logits.
inline train_result train_online(model & m, const std::vector<int32_t> & tokens, const train_params & p,
                                 const online_train_params & op, thread_pool * pool) {
    check_tokens(m, tokens);
    if (op.rls ? !(op.forgetting_factor > 0.0 && op.forgetting_factor <= 1.0) || !(op.reg > 0.0) || !std::isfinite(op.reg)
               : !(op.learning_rate > 0.0) || !std::isfinite(op.learning_rate) || !(op.weight_decay >= 0.0) || !std::isfinite(op.weight_decay)) {
        throw std::invalid_argument("RLS needs a forgetting factor in (0, 1] and a regularization > 0; "
                                    "SGD a learning rate > 0 and a weight decay >= 0");
    }
    const detail::sequences sp = detail::split(tokens.size(), p);
    if (op.rls && p.calibrate && sp.n_val == 0) {
        throw std::invalid_argument("calibrating an RLS readout needs held-out data: give a held-out fraction > 0 or no calibration");
    }
    const size_t R = m.cfg.n_res, V = m.cfg.n_vocab, batch = detail::batch_sequences(m, p);
    const size_t n_fit = sp.n_seq - sp.n_val;
    std::vector<float> w = m.readout_floats();
    std::vector<double> P;
    if (op.rls) {
        P.assign(R * R, 0.0);
        for (size_t r = 0; r < R; ++r) {
            P[r * R + r] = 1.0 / op.reg;
        }
    }
    const double f = op.forgetting_factor;
    std::vector<double> g(R);
    std::vector<float>  k(R), z(V);
    std::vector<float>   X;
    std::vector<int32_t> y;
    train_result res;
    for (size_t s = 0; s < n_fit; s += batch) {
        detail::collect(m, tokens, p, s, std::min(n_fit, s + batch), X, y, pool);
        for (size_t t = 0; t < y.size(); ++t) {
            const float * x = &X[t * R];
            const int32_t target = y[t];
            if (op.rls) {
                parallel_ranges(pool, R, 64, [&](size_t i0, size_t i1) {
                    for (size_t i = i0; i < i1; ++i) {
                        g[i] = dot(&P[i * R], x, R);
                    }
                });
                const double denom = f + dot(g.data(), x, R);
                if (!(denom > 0.0) || !std::isfinite(denom)) {
                    throw std::runtime_error("RLS lost positive definiteness: raise the regularization or the forgetting factor");
                }
                for (size_t i = 0; i < R; ++i) {
                    k[i] = (float) (g[i] / denom);
                }
                parallel_ranges(pool, V, 16, [&](size_t v0, size_t v1) {
                    for (size_t v = v0; v < v1; ++v) {
                        float * wv = &w[v * R];
                        const float e = (target == (int32_t) v ? 1.0f : 0.0f) - dot(wv, x, R);
                        for (size_t r = 0; r < R; ++r) {
                            wv[r] += e * k[r];
                        }
                    }
                });
                parallel_ranges(pool, R, 64, [&](size_t i0, size_t i1) {
                    for (size_t i = i0; i < i1; ++i) {
                        double * pi = &P[i * R];
                        const double ki = g[i] / denom;
                        for (size_t j = 0; j < R; ++j) {
                            pi[j] = (pi[j] - ki * g[j]) / f;
                        }
                    }
                });
            } else {
                parallel_ranges(pool, V, 64, [&](size_t v0, size_t v1) {
                    for (size_t v = v0; v < v1; ++v) {
                        z[v] = dot(&w[v * R], x, R);
                    }
                });
                const float zmax = *std::max_element(z.begin(), z.end());
                double sum = 0.0;
                for (size_t v = 0; v < V; ++v) {
                    sum += std::exp((double) (z[v] - zmax));
                }
                const double lr = op.learning_rate, wd = op.weight_decay;
                parallel_ranges(pool, V, 64, [&](size_t v0, size_t v1) {
                    for (size_t v = v0; v < v1; ++v) {
                        const double prob = std::exp((double) (z[v] - zmax)) / sum;
                        const float  c    = (float) (lr * ((target == (int32_t) v ? 1.0 : 0.0) - prob));
                        float * wv = &w[v * R];
                        for (size_t r = 0; r < R; ++r) {
                            wv[r] += c * x[r];
                            if (wd > 0.0) {
                                wv[r] -= (float) (lr * wd) * wv[r];
                            }
                        }
                    }
                });
            }
        }
        res.n_train += y.size();
        if (p.verbose) {
            fprintf(stderr, "\r  samples: %zu / %zu", res.n_train, n_fit * (p.seq_len - p.washout));
        }
    }
    if (p.verbose) {
        fprintf(stderr, "\n");
    }

    double temperature = op.rls ? 1.0 : 0.0;
    if (sp.n_val) {
        std::vector<float>   zv;
        std::vector<int32_t> yv;
        for (size_t s = n_fit; s < sp.n_seq; s += batch) {
            detail::collect(m, tokens, p, s, std::min(sp.n_seq, s + batch), X, y, pool);
            const size_t base = zv.size();
            zv.resize(base + y.size() * V);
            parallel_ranges(pool, y.size(), 64, [&](size_t t0, size_t t1) {
                for (size_t t = t0; t < t1; ++t) {
                    for (size_t v = 0; v < V; ++v) {
                        zv[base + t * V + v] = dot(&w[v * R], &X[t * R], R);
                    }
                }
            });
            yv.insert(yv.end(), y.begin(), y.end());
        }
        if (op.rls && p.calibrate) {
            temperature = detail::fit_temperature(zv, yv, V, pool);
        }
        res.val_bits = detail::mean_bits(zv, yv, V, op.rls ? temperature : 1.0, pool);
        res.val_acc  = detail::accuracy(zv, yv, V);
    }
    if (op.rls) {
        for (size_t i = 0; i < w.size(); ++i) {
            w[i] *= (float) temperature;
        }
    }
    m.temperature = (float) temperature;
    m.w_out       = matrix::make(TYPE_F32, V, R, w.data());
    m.trained     = true;
    res.lambda    = op.rls ? op.reg : 0.0;
    return res;
}

//
// JSON configs: one flat object, with the keys of the ESNConfig of the former
// Python trainer, so its configs still load (--config / --save-config)
//

struct json_value {
    enum kind_t { NUMBER, STRING, BOOLEAN, NUL } kind;
    double      number;
    std::string text;
    bool        boolean;
    json_value() : kind(NUL), number(0.0), boolean(false) {}
};

inline std::map<std::string, json_value> parse_json_object(const std::string & s) {
    size_t i = 0;
    auto fail = [&](const std::string & why) -> void {
        throw std::invalid_argument("config: " + why + " at offset " + std::to_string(i));
    };
    auto ws = [&]() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) {
            ++i;
        }
    };
    auto expect = [&](char c) {
        ws();
        if (i >= s.size() || s[i] != c) {
            fail(std::string("expected '") + c + "'");
        }
        ++i;
    };
    auto string = [&]() -> std::string {
        expect('"');
        std::string out;
        while (i < s.size() && s[i] != '"') {
            char c = s[i++];
            if (c == '\\') {
                if (i >= s.size()) {
                    fail("bad escape");
                }
                const char e = s[i++];
                switch (e) {
                    case '"': case '\\': case '/': c = e; break;
                    case 'b': c = '\b'; break;
                    case 'f': c = '\f'; break;
                    case 'n': c = '\n'; break;
                    case 'r': c = '\r'; break;
                    case 't': c = '\t'; break;
                    case 'u': {
                        if (s.size() - i < 4) {
                            fail("bad escape");
                        }
                        const unsigned long cp = std::strtoul(s.substr(i, 4).c_str(), nullptr, 16);
                        if (cp == 0 || cp > 0x7f) {
                            fail("only ASCII \\u escapes are supported");
                        }
                        c = (char) cp;
                        i += 4;
                        break;
                    }
                    default: fail("bad escape");
                }
            } else if ((unsigned char) c < 0x20) {
                fail("control character in a string");
            }
            out.push_back(c);
        }
        expect('"');
        return out;
    };

    std::map<std::string, json_value> out;
    expect('{');
    ws();
    if (i < s.size() && s[i] == '}') {
        ++i;
    } else {
        for (;;) {
            const std::string key = string();
            expect(':');
            ws();
            json_value v;
            if (i < s.size() && s[i] == '"') {
                v.kind = json_value::STRING;
                v.text = string();
            } else if (s.compare(i, 4, "true") == 0) {
                v.kind = json_value::BOOLEAN; v.boolean = true; i += 4;
            } else if (s.compare(i, 5, "false") == 0) {
                v.kind = json_value::BOOLEAN; i += 5;
            } else if (s.compare(i, 4, "null") == 0) {
                i += 4;
            } else {
                const size_t b = i;
                while (i < s.size() && std::strchr("+-0123456789.eE", s[i]) && s[i] != '\0') {
                    ++i;
                }
                if (b == i) {
                    fail("expected a number, string, true, false or null (nested values are not supported)");
                }
                char * end = nullptr;
                const std::string num = s.substr(b, i - b);
                v.number = std::strtod(num.c_str(), &end);
                if (end != num.c_str() + num.size() || !std::isfinite(v.number)) {
                    fail("bad number");
                }
                v.kind = json_value::NUMBER;
            }
            if (out.count(key)) {
                fail("duplicate key " + key);
            }
            out[key] = v;
            ws();
            if (i < s.size() && s[i] == ',') {
                ++i;
                continue;
            }
            expect('}');
            break;
        }
    }
    ws();
    if (i != s.size()) {
        fail("trailing characters");
    }
    return out;
}

// Applies a config's keys to cfg (and the seed and a fixed ridge penalty,
// when given; regularization is left alone otherwise). Unknown keys and values outside a key's type are errors.
inline void config_from_json(const std::string & text, config & cfg, uint64_t & seed, double & regularization) {
    const std::map<std::string, json_value> obj = parse_json_object(text);
    for (std::map<std::string, json_value>::const_iterator it = obj.begin(); it != obj.end(); ++it) {
        const std::string & k = it->first;
        const json_value &  v = it->second;
        auto num = [&]() -> double {
            if (v.kind != json_value::NUMBER) {
                throw std::invalid_argument("config: " + k + " must be a number");
            }
            return v.number;
        };
        auto count = [&]() -> uint32_t {
            const double d = num();
            if (d < 0.0 || d > 4294967295.0 || d != std::floor(d)) {
                throw std::invalid_argument("config: " + k + " must be a non-negative integer");
            }
            return (uint32_t) d;
        };
        auto flag = [&]() -> bool {
            if (v.kind != json_value::BOOLEAN) {
                throw std::invalid_argument("config: " + k + " must be true or false");
            }
            return v.boolean;
        };
        if      (k == "vocab_size")       { cfg.n_vocab          = count(); }
        else if (k == "embedding_dim")    { cfg.n_embd           = count(); }
        else if (k == "reservoir_size")   { cfg.n_res            = count(); }
        else if (k == "context_length")   { cfg.n_ctx            = count(); }
        else if (k == "spectral_radius")  { cfg.spectral_radius  = (float) num(); }
        else if (k == "sparsity")         { cfg.connectivity     = (float) num(); }
        else if (k == "leaking_rate")     { cfg.leaking_rate     = (float) num(); }
        else if (k == "input_scaling")    { cfg.input_scaling    = (float) num(); }
        else if (k == "feedback_scaling") { cfg.feedback_scaling = (float) num(); }
        else if (k == "noise_level")      { cfg.noise_level      = (float) num(); }
        else if (k == "activation_type")  { cfg.act              = count(); }
        else if (k == "use_bias")         { cfg.use_bias         = flag(); }
        else if (k == "regularization")   { regularization       = num(); }
        else if (k == "seed")             { seed                 = count(); }
        else if (k == "bidirectional") {
            if (flag()) {
                throw std::invalid_argument("config: bidirectional reservoirs are not supported: at position t a backward "
                                            "pass has already read token t+1, the readout's target");
            }
        } else if (k == "tokenizer") {
            if (v.kind != json_value::STRING || (v.text != "byte" && v.text != "none")) {
                throw std::invalid_argument("config: tokenizer must be \"byte\" or \"none\"");
            }
            cfg.byte_tokenizer = v.text == "byte";
        } else {
            throw std::invalid_argument("config: unknown key " + k);
        }
    }
}

// regularization < 0: none fixed (the penalty is chosen on held-out data)
inline std::string config_to_json(const config & cfg, uint64_t seed, double regularization) {
    char reg[64] = "";
    if (regularization >= 0.0) {
        snprintf(reg, sizeof(reg), "  \"regularization\": %.17g,\n", regularization);
    }
    char buf[1024];
    snprintf(buf, sizeof(buf),
             "{\n  \"vocab_size\": %u,\n  \"embedding_dim\": %u,\n  \"reservoir_size\": %u,\n"
             "  \"spectral_radius\": %.9g,\n  \"sparsity\": %.9g,\n  \"leaking_rate\": %.9g,\n"
             "  \"input_scaling\": %.9g,\n  \"feedback_scaling\": %.9g,\n  \"noise_level\": %.9g,\n"
             "  \"activation_type\": %u,\n  \"bidirectional\": false,\n  \"use_bias\": %s,\n"
             "  \"context_length\": %u,\n%s  \"seed\": %llu,\n  \"tokenizer\": \"%s\"\n}\n",
             cfg.n_vocab, cfg.n_embd, cfg.n_res, cfg.spectral_radius, cfg.connectivity, cfg.leaking_rate,
             cfg.input_scaling, cfg.feedback_scaling, cfg.noise_level, cfg.act, cfg.use_bias ? "true" : "false",
             cfg.n_ctx, reg, (unsigned long long) seed, cfg.byte_tokenizer ? "byte" : "none");
    return buf;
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
        uint8_t b[4];
        put_f32(b, v);
        buf.append((const char *) b, 4);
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

// general.file_type of a model whose largest tensor is W_res
inline uint32_t file_type_of(uint32_t res_type) {
    switch (res_type) {
        case TYPE_F16:  return 1;
        case TYPE_Q4_0: return 2;
        case TYPE_Q8_0: return 7;
        default:        return 0;
    }
}

// input_table: store d[token] (esn_input_table), which llama.cpp then reads
// instead of computing the drive
inline void save_gguf(const model & m, const std::string & path, bool input_table = true) {
    if (m.w_out.empty()) {
        throw std::logic_error("the model has no readout");
    }
    const online_metadata & on = m.online;
    if (on.enabled) {
        if (on.mode > 2 || !on.freeze || on.window == 0 || on.buf_size == 0 || !(on.decay >= 0.0f && on.decay < 1.0f) ||
            !(on.lr > 0.0f) || !(on.reg >= 0.0f) || (on.mode != 2 && !(on.reg > 0.0f))) {
            throw std::invalid_argument("invalid online-learning metadata");
        }
        if (on.mode != 2 && !(m.temperature > 0.0f)) {
            throw std::invalid_argument("ridge and RLS adaptation need a least-squares readout (esn.output_temperature): "
                                        "train it by ridge regression or RLS, or select SGD");
        }
    }
    const uint64_t R = m.cfg.n_res, E = m.cfg.n_embd, V = m.cfg.n_vocab;

    byte_writer kv;
    uint64_t    n_kv = 0;
    auto key  = [&](const char * k, gguf_kind t) { kv.str(k); kv.u32(t); ++n_kv; };
    auto u32  = [&](const char * k, uint32_t v)  { key(k, G_U32);  kv.u32(v); };
    auto f32  = [&](const char * k, float v)     { key(k, G_F32);  kv.f32(v); };
    auto flag = [&](const char * k, bool v)      { key(k, G_BOOL); kv.uint(v, 1); };
    auto str  = [&](const char * k, const char * v) { key(k, G_STR); kv.str(v); };

    str("general.architecture", "esn");
    str("general.name",         "ESN Model");
    u32("general.file_type",    file_type_of(m.w_res.type));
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
    f32 ("esn.noise_level",     m.cfg.noise_level);
    u32 ("esn.activation_type", m.cfg.act);
    flag("esn.bidirectional",   false);
    if (m.temperature > 0.0f) {
        f32("esn.output_temperature", m.temperature);
    }
    if (on.enabled) {
        flag("esn.online_learning.enabled",  true);
        f32 ("esn.online_learning.rate",     on.lr);
        f32 ("esn.online_learning.reg",      on.reg);
        u32 ("esn.online_learning.buf_size", on.buf_size);
        u32 ("esn.online_learning.mode",     on.mode);
        f32 ("esn.online_learning.decay",    on.decay);
        flag("esn.freeze_reservoir",         on.freeze);
        u32 ("esn.replay_window",            on.window);
    }
    if (m.cfg.byte_tokenizer) {
        str("tokenizer.ggml.model", "rwkv");
        key("tokenizer.ggml.tokens", G_ARR);
        kv.u32(G_STR);
        kv.u64(V);
        for (int b = 0; b < 256; ++b) {
            kv.str(byte_token(b));
        }
        key("tokenizer.ggml.token_type", G_ARR);
        kv.u32(G_I32);
        kv.u64(V);
        for (int b = 0; b < 256; ++b) {
            kv.u32(1); // normal
        }
        flag("tokenizer.ggml.add_bos_token", false);
        flag("tokenizer.ggml.add_eos_token", false);
    } else {
        str("tokenizer.ggml.model", "no_vocab");
    }

    // a vector is a matrix with one row
    std::vector<matrix> vectors;
    auto vec = [&](const std::vector<float> & v) -> const matrix * {
        vectors.push_back(matrix::make(TYPE_F32, 1, v.size(), v.data()));
        return &vectors.back();
    };
    vectors.reserve(4);
    matrix table;
    if (input_table && m.input_table.empty()) {
        table = matrix::make(TYPE_F32, V, R, m.drive.data());
    }

    struct tensor {
        const char *          name;
        std::vector<uint64_t> ne; // ne[0] is the contiguous dimension
        const matrix *        data;
    };
    std::vector<tensor> tensors;
    auto add = [&](const char * name, uint64_t ne0, uint64_t ne1, const matrix * data) {
        tensor t;
        t.name = name;
        t.ne.push_back(ne0);
        if (ne1) {
            t.ne.push_back(ne1);
        }
        t.data = data;
        tensors.push_back(t);
    };
    add("token_embd.weight",            E, V, &m.tok_embd);
    add("esn_input_weights.weight",     E, R, &m.w_in);
    add("esn_reservoir_weights.weight", R, R, &m.w_res);
    add("output_norm.weight",           R, 0, vec(m.norm));
    add("esn_output_weights.weight",    R, V, &m.w_out);
    if (!m.w_fb.empty())        { add("esn_feedback_weights.weight", R, V, &m.w_fb); }
    if (!m.b_in.empty())        { add("esn_input_bias.weight",       R, 0, vec(m.b_in)); }
    if (!m.b_res.empty())       { add("esn_reservoir_bias.weight",   R, 0, vec(m.b_res)); }
    if (input_table) {
        add("esn_input_table.weight", R, V, m.input_table.empty() ? &table : &m.input_table);
    }

    byte_writer head;
    head.buf = "GGUF";
    head.u32(3);
    head.u64(tensors.size());
    head.u64(n_kv);
    head.buf += kv.buf;
    uint64_t offset = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const tensor & t = tensors[i];
        head.str(t.name);
        head.u32((uint32_t) t.ne.size());
        for (size_t d = 0; d < t.ne.size(); ++d) {
            head.u64(t.ne[d]);
        }
        head.u32(t.data->type);
        head.u64(offset);
        offset += (t.data->rows * row_bytes(t.data->type, t.data->cols) + 31) / 32 * 32;
    }
    head.pad(32);

    std::ofstream out(path.c_str(), std::ios::binary);
    out.write(head.buf.data(), (std::streamsize) head.buf.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
        const matrix & t = *tensors[i].data;
        size_t written = 0;
        for (size_t r = 0; r < t.rows; ++r) {
            const std::vector<uint8_t> row = t.row_storage(r);
            out.write((const char *) row.data(), (std::streamsize) row.size());
            written += row.size();
        }
        const std::string pad((32 - written % 32) % 32, '\0');
        out.write(pad.data(), (std::streamsize) pad.size());
    }
    out.close();
    if (!out) {
        throw std::runtime_error("cannot write " + path);
    }
}

inline std::vector<uint8_t> read_file(const std::string & path) {
    std::ifstream in(path.c_str(), std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open " + path);
    }
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (in.bad()) {
        throw std::runtime_error("cannot read " + path);
    }
    return data;
}

// Loads an ESN written by save_gguf, the former Python trainer or
// llama-quantize, with F32, F16, Q8_0 or Q4_0 tensors. Anything else is an
// error, as are models llama.cpp itself would refuse.
inline model load_gguf(const std::string & path) {
    const std::vector<uint8_t> file = read_file(path);
    size_t pos = 0;
    auto fail = [&](const std::string & why) -> void { throw std::runtime_error(path + ": " + why); };
    auto take = [&](uint64_t n) -> const uint8_t * {
        if (n > file.size() - pos) {
            fail("truncated file");
        }
        const uint8_t * p = file.data() + pos;
        pos += (size_t) n;
        return p;
    };
    auto uint = [&](int n_bytes) -> uint64_t {
        const uint8_t * p = take((uint64_t) n_bytes);
        uint64_t v = 0;
        for (int i = 0; i < n_bytes; ++i) {
            v |= (uint64_t) p[i] << (8 * i);
        }
        return v;
    };
    auto str = [&]() -> std::string {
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
            num[k] = get_f32(take(4));
        } else if (t == G_U32 || t == G_BOOL) {
            num[k] = (double) uint(size_of[t]);
        } else if (t <= G_F64) {
            take((uint64_t) size_of[t]); // no key read below has another type
        } else {
            fail("bad value type for " + k);
        }
    }
    auto has = [&](const char * k) { return num.count(k) != 0; };
    auto get = [&](const char * k) -> double {
        if (!has(k)) {
            fail(std::string("missing key ") + k);
        }
        return num[k];
    };
    auto get_or = [&](const char * k, double def) -> double { return has(k) ? num[k] : def; };
    if (text["general.architecture"] != "esn") {
        fail("not an ESN model");
    }

    model m;
    const std::string tok = text["tokenizer.ggml.model"];
    if (tok == "rwkv") {
        m.cfg.byte_tokenizer = true;
    } else if (tok == "no_vocab") {
        m.cfg.byte_tokenizer = false;
    } else {
        fail("unsupported tokenizer '" + tok + "' (byte-level rwkv or no_vocab)");
    }
    m.cfg.n_res            = (uint32_t) get("esn.reservoir_size");
    m.cfg.n_embd           = (uint32_t) get("esn.embedding_length");
    m.cfg.n_ctx            = (uint32_t) get_or("esn.context_length", 2048.0);
    m.cfg.spectral_radius  = (float)    get("esn.spectral_radius");
    m.cfg.connectivity     = (float)    get("esn.sparsity");
    m.cfg.leaking_rate     = (float)    get("esn.leaking_rate");
    m.cfg.input_scaling    = (float)    get("esn.input_scaling");
    m.cfg.feedback_scaling = (float)    get_or("esn.feedback_scaling", 0.0);
    m.cfg.noise_level      = (float)    get_or("esn.noise_level", 0.0);
    m.cfg.act              = (uint32_t) get_or("esn.activation_type", 0.0);
    m.temperature          = (float)    get_or("esn.output_temperature", 0.0);
    if (!(m.temperature >= 0.0f) || !std::isfinite(m.temperature)) {
        fail("bad esn.output_temperature");
    }
    if (m.cfg.feedback_scaling > 0.0f && get_or("esn.feedback_token", 0.0) == 0.0) {
        fail("feedback without esn.feedback_token: the model must be retrained");
    }
    if (get_or("esn.bidirectional", 0.0) != 0.0 || get_or("esn.n_levels", 1.0) != 1.0 ||
        get_or("esn.lateral_links", 0.0) != 0.0 || get_or("esn.top_down_mod", 0.0) != 0.0) {
        fail("bidirectional and hierarchical reservoirs are not supported");
    }
    online_metadata & on = m.online;
    on.enabled  = get_or("esn.online_learning.enabled", 0.0) != 0.0;
    on.lr       = (float)    get_or("esn.online_learning.rate",     on.lr);
    on.reg      = (float)    get_or("esn.online_learning.reg",      on.reg);
    on.buf_size = (uint32_t) get_or("esn.online_learning.buf_size", on.buf_size);
    on.mode     = (uint32_t) get_or("esn.online_learning.mode",     on.mode);
    on.decay    = (float)    get_or("esn.online_learning.decay",    on.decay);
    on.freeze   =            get_or("esn.freeze_reservoir", 1.0) != 0.0;
    on.window   = (uint32_t) get_or("esn.replay_window",            on.window);
    if (on.enabled && (on.mode > 2 || !(on.lr > 0.0f) || !(on.reg >= 0.0f) || (on.mode != 2 && !(on.reg > 0.0f)) ||
                       !(on.decay >= 0.0f && on.decay < 1.0f) || !on.freeze)) {
        fail("invalid online-learning metadata");
    }

    struct info {
        std::vector<uint64_t> ne;
        uint32_t              type;
        uint64_t              offset;
    };
    std::map<std::string, info> infos;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        const std::string name = str();
        info t;
        const uint64_t n_dims = uint(4);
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

    m.cfg.n_vocab = has("esn.vocab_size") ? (uint32_t) get("esn.vocab_size")
                  : infos.count("token_embd.weight") && infos["token_embd.weight"].ne.size() == 2
                  ? (uint32_t) infos["token_embd.weight"].ne[1] : 0;
    {
        // the storage type of W_res, as validate() checks sizes against it
        const std::map<std::string, info>::const_iterator it = infos.find("esn_reservoir_weights.weight");
        m.cfg.res_type = it == infos.end() ? TYPE_F32 : it->second.type;
    }
    try {
        m.cfg.validate();
    } catch (const std::invalid_argument & e) {
        fail(e.what());
    }

    const uint64_t R = m.cfg.n_res, E = m.cfg.n_embd, V = m.cfg.n_vocab;
    auto tensor = [&](const char * name, uint64_t rows, uint64_t cols, bool required) -> matrix {
        const std::map<std::string, info>::const_iterator it = infos.find(name);
        if (it == infos.end()) {
            if (required) {
                fail(std::string("missing tensor ") + name);
            }
            return matrix();
        }
        const info & t = it->second;
        std::vector<uint64_t> want(1, cols);
        if (rows > 1 || t.ne.size() > 1) {
            want.push_back(rows);
        }
        if (t.ne != want) {
            fail(std::string("unexpected shape of ") + name);
        }
        if (!type_supported(t.type)) {
            fail(std::string(name) + " has a tensor type this implementation does not support (f32, f16, q8_0, q4_0)");
        }
        if (cols % block_elems(t.type) != 0) {
            fail(std::string("bad block layout of ") + name);
        }
        const uint64_t n_bytes = rows * row_bytes(t.type, (size_t) cols); // each dimension is at most 2^24
        if (data_begin > file.size() || t.offset > file.size() - data_begin) {
            fail("truncated file");
        }
        pos = (size_t) (data_begin + t.offset);
        const uint8_t * p = take(n_bytes);
        matrix mt = matrix::from_raw(t.type, (size_t) rows, (size_t) cols, p);
        if (!mt.is_sparse) {
            for (size_t i = 0; i < mt.dense.size(); ++i) {
                if (!std::isfinite(mt.dense[i])) {
                    fail(std::string(name) + " holds values that are not finite");
                }
            }
        } else {
            for (size_t i = 0; i < mt.sparse.val.size(); ++i) {
                if (!std::isfinite(mt.sparse.val[i])) {
                    fail(std::string(name) + " holds values that are not finite");
                }
            }
        }
        return mt;
    };
    auto vec1d = [&](const char * name, bool required) -> std::vector<float> {
        const matrix v = tensor(name, 1, R, required);
        std::vector<float> out;
        if (!v.empty()) {
            out.resize(R);
            v.row(0, out.data());
        }
        return out;
    };
    m.tok_embd    = tensor("token_embd.weight",            V, E, true);
    m.w_in        = tensor("esn_input_weights.weight",     R, E, true);
    m.w_res       = tensor("esn_reservoir_weights.weight", R, R, true);
    m.w_out       = tensor("esn_output_weights.weight",    V, R, true);
    m.input_table = tensor("esn_input_table.weight",       V, R, false);
    m.norm        = vec1d("output_norm.weight", true);
    m.b_in        = vec1d("esn_input_bias.weight", false);
    m.b_res       = vec1d("esn_reservoir_bias.weight", false);
    m.cfg.use_bias = !m.b_in.empty() || !m.b_res.empty();
    if (m.cfg.feedback_scaling > 0.0f) {
        m.w_fb = tensor("esn_feedback_weights.weight", V, R, true);
    }
    m.trained = true;
    m.build_drive();
    return m;
}

} // namespace esn
