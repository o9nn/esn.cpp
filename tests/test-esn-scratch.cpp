// Checks examples/esn-scratch, the ESN written on the C++ standard library
// alone, against known answers and against llama.cpp:
//   A  spectral radius of matrices whose eigenvalues are known
//   B  ridge regression solves the normal equations; a singular system is refused
//   C  the trained model does not depend on the number of threads
//   D  for every activation, with and without feedback and bias: training
//      learns, the GGUF reloads unchanged, and llama.cpp computes the same logits
//   E  damaged and unsupported files are errors
//   F  llama_esn_update_readout adapts a model exported for it

#ifdef NDEBUG
#undef NDEBUG
#endif

#include "../examples/esn-scratch/esn-scratch.h"

#include "llama.h"
#include "ggml-backend.h"

#include <cassert>
#include <filesystem>

using namespace esn_scratch;

static sparse_matrix to_sparse(const std::vector<double> & A, size_t n) {
    sparse_matrix W;
    W.row_begin.push_back(0);
    for (size_t r = 0; r < n; ++r) {
        for (size_t c = 0; c < n; ++c) {
            if (A[r * n + c] != 0.0) {
                W.col.push_back((int32_t) c);
                W.val.push_back((float) A[r * n + c]);
            }
        }
        W.row_begin.push_back(W.col.size());
    }
    return W;
}

static std::vector<uint8_t> make_text(size_t n, uint64_t seed) {
    static const char * const words[] = { "echo ", "state ", "network ", "reservoir ", "readout. ", "the ", "a ", "ridge " };
    rng gen(seed);
    std::string s;
    while (s.size() < n) {
        s += words[gen.next() % 8];
    }
    return std::vector<uint8_t>(s.begin(), s.begin() + (std::ptrdiff_t) n);
}

static bool throws(const std::string & path) {
    try {
        load_gguf(path);
    } catch (const std::runtime_error &) {
        return true;
    }
    return false;
}

static void write_bytes(const std::string & path, const std::vector<uint8_t> & data) {
    std::ofstream out(path, std::ios::binary);
    out.write((const char *) data.data(), (std::streamsize) data.size());
}

static llama_model * load_cpu(const std::string & path) {
    ggml_backend_dev_t none[] = { nullptr };
    llama_model_params mp = llama_model_default_params();
    mp.devices         = none;
    mp.use_extra_bufts = false; // an adapted readout must be readable
    llama_model * lm = llama_model_load_from_file(path.c_str(), mp);
    assert(lm);
    return lm;
}

static llama_context * make_ctx(llama_model * lm) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx   = 512;
    cp.n_batch = 512;
    llama_context * ctx = llama_init_from_model(lm, cp);
    assert(ctx);
    return ctx;
}

int main() {
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    ggml_backend_load_all();
    const std::string path = (std::filesystem::temp_directory_path() / "test-esn-scratch.gguf").string();

    // A
    {
        // a cyclic shift scaled by 0.7: every eigenvalue has modulus 0.7
        const size_t n = 50;
        std::vector<double> A(n * n, 0.0);
        for (size_t i = 0; i < n; ++i) {
            A[i * n + (i + 1) % n] = 0.7;
        }
        const double shift = spectral_radius(to_sparse(A, n), 2);
        // triangular with a coupled 2x2 block: 1 +- 2i outweighs the diagonal
        std::vector<double> B(n * n, 0.0);
        rng gen(3);
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = i + 1; j < n; ++j) {
                B[i * n + j] = 0.1 * gen.normal();
            }
            B[i * n + i] = 0.02 * (double) i;
        }
        B[7 * n + 7] = 1.0; B[7 * n + 8] = -2.0;
        B[8 * n + 7] = 2.0; B[8 * n + 8] =  1.0;
        const double block = spectral_radius(to_sparse(B, n), 1);
        const double one   = spectral_radius(to_sparse({ -3.0 }, 1), 1);
        printf("  A  spectral radius: %.9f (0.7), %.9f (sqrt 5), %g (3): ", shift, block, one);
        assert(std::fabs(shift - 0.7) < 1e-6 && std::fabs(block - std::sqrt(5.0)) < 1e-6 && one == 3.0);
        printf("ok\n");
    }

    // B
    {
        const size_t R = 150, n = 400; // more than two Cholesky blocks
        const double lambda = 0.5;
        rng gen(5);
        std::vector<float>   X(n * R);
        std::vector<uint8_t> y(n);
        for (auto & v : X) { v = (float) gen.normal(); }
        for (auto & v : y) { v = (uint8_t) (gen.next() % N_VOCAB); }
        normal_equations eq(R);
        eq.accumulate(X, y, 3);
        std::vector<float> W;
        assert(eq.solve(lambda, 3, W));
        // gradient of |Y - X W^T|^2 + lambda |W|^2 at the solution
        double worst = 0.0;
        for (size_t k = 0; k < N_VOCAB; ++k) {
            std::vector<double> grad(R);
            for (size_t i = 0; i < R; ++i) {
                grad[i] = lambda * W[k * R + i];
            }
            for (size_t t = 0; t < n; ++t) {
                const double err = (double) dot(&W[k * R], &X[t * R], R) - (y[t] == k ? 1.0 : 0.0);
                for (size_t i = 0; i < R; ++i) {
                    grad[i] += err * X[t * R + i];
                }
            }
            for (double g : grad) {
                worst = std::max(worst, std::fabs(g));
            }
        }
        // fewer samples than features, and a lambda below rounding
        normal_equations thin(R);
        thin.accumulate(std::vector<float>(X.begin(), X.begin() + 10 * R), std::vector<uint8_t>(y.begin(), y.begin() + 10), 2);
        const bool refused = !thin.solve(1e-30, 2, W);
        printf("  B  ridge gradient at the solution %.2g, singular system refused: ", worst);
        assert(worst < 1e-3 && refused);
        printf("ok\n");
    }

    const std::vector<uint8_t> text = make_text(12000, 1);
    const std::vector<uint8_t> test = make_text(300, 2);
    train_params tp;
    tp.seq_len = 128;
    tp.verbose = false;

    // C
    {
        std::vector<float> first;
        for (int threads : { 1, 3 }) {
            model m;
            m.cfg.n_res  = 100;
            m.cfg.n_embd = 16;
            m.init(9, threads);
            tp.n_threads = threads;
            train(m, text, tp);
            if (first.empty()) {
                first = m.w_out;
            } else {
                assert(first == m.w_out);
            }
        }
        printf("  C  same model on 1 and 3 threads: ok\n");
    }

    // D
    const char * const names[] = { "tanh", "sigmoid", "leaky_relu" };
    for (uint32_t act : { TANH, SIGMOID, LEAKY_RELU }) {
        for (bool extras : { false, true }) {
            model m;
            m.cfg.n_res            = 128;
            m.cfg.n_embd           = 32;
            m.cfg.act              = act;
            m.cfg.use_bias         = extras;
            m.cfg.feedback_scaling = extras ? 0.5f : 0.0f;
            m.init(11, 2);
            train(m, text, tp);
            const eval_result r = evaluate(m, test);
            save_gguf(m, path);
            const model back = load_gguf(path);
            assert(back.w_out == m.w_out && back.w_res.val == m.w_res.val && back.drive == m.drive);

            llama_model   * lm  = load_cpu(path);
            llama_context * ctx = make_ctx(lm);
            const llama_vocab * vocab = llama_model_get_vocab(lm);
            assert(llama_vocab_n_tokens(vocab) == N_VOCAB);
            // the tokenizer maps every byte to its own value
            std::string all;
            for (int b = 1; b < 256; ++b) {
                all.push_back((char) b);
            }
            std::vector<llama_token> ids(300);
            assert(llama_tokenize(vocab, all.data(), (int32_t) all.size(), ids.data(), (int32_t) ids.size(), true, true) == 255);
            for (int b = 1; b < 256; ++b) {
                assert(ids[b - 1] == b);
            }

            llama_batch batch = llama_batch_init((int32_t) test.size(), 0, 1);
            for (size_t t = 0; t < test.size(); ++t) {
                batch.token[t]     = test[t];
                batch.pos[t]       = (llama_pos) t;
                batch.n_seq_id[t]  = 1;
                batch.seq_id[t][0] = 0;
                batch.logits[t]    = 1;
            }
            batch.n_tokens = (int32_t) test.size();
            assert(llama_decode(ctx, batch) == 0);
            session s(m);
            double diff = 0.0, top = 0.0;
            for (size_t t = 0; t < test.size(); ++t) {
                const auto &  z  = s.feed(test[t]);
                const float * lz = llama_get_logits_ith(ctx, (int32_t) t);
                for (int k = 0; k < N_VOCAB; ++k) {
                    diff = std::max(diff, (double) std::fabs(z[k] - lz[k]));
                    top  = std::max(top,  (double) std::fabs(z[k]));
                }
            }
            printf("  D  %-10s%s %.3f bits/byte, llama.cpp logits differ by %.2g (relative): ",
                    names[act], extras ? " + feedback + bias:" : ":", r.bits, diff / top);
            assert(r.bits < 3.0);
            assert(diff / top < 1e-4);
            printf("ok\n");
            llama_batch_free(batch);
            llama_free(ctx);
            llama_model_free(lm);
        }
    }

    // E
    {
        const std::vector<uint8_t> good = read_file(path);
        for (size_t keep : { (size_t) 0, (size_t) 3, (size_t) 20, (size_t) 900, good.size() / 2, good.size() - 64 }) {
            write_bytes(path, std::vector<uint8_t>(good.begin(), good.begin() + (std::ptrdiff_t) keep));
            assert(throws(path));
        }
        std::vector<uint8_t> bad = good;
        bad[4] = 2; // version
        write_bytes(path, bad);
        assert(throws(path));
        bad = good;
        const std::string name = "esn_output_weights.weight";
        const auto at = std::search(bad.begin(), bad.end(), name.begin(), name.end());
        assert(at != bad.end());
        at[(std::ptrdiff_t) name.size() + 4 + 16] = 8; // tensor type Q8_0
        write_bytes(path, bad);
        assert(throws(path));
        printf("  E  damaged and unsupported files are errors: ok\n");
    }

    // F
    {
        model m;
        m.cfg.n_res  = 128;
        m.cfg.n_embd = 32;
        m.init(13, 2);
        train(m, text, tp);
        save_gguf(m, path, true);
        llama_model * lm = load_cpu(path);
        assert(llama_esn_is_adaptive(lm));
        llama_context * ctx = make_ctx(lm);
        llama_token tok = 'e';
        const llama_token target = 'Z';
        assert(llama_decode(ctx, llama_batch_get_one(&tok, 1)) == 0);
        const float before = llama_get_logits_ith(ctx, -1)[target];
        const llama_esn_feedback_event ev = { LLAMA_ESN_FEEDBACK_CORRECTION, 0, 0, 0.0f, &target, 1 };
        assert(llama_esn_submit_feedback(ctx, &ev, 1) == 0);
        const llama_esn_online_params op = llama_esn_model_online_params(lm);
        assert(llama_esn_update_readout(ctx, &op) == 1);
        llama_memory_clear(llama_get_memory(ctx), true);
        assert(llama_decode(ctx, llama_batch_get_one(&tok, 1)) == 0);
        const float after = llama_get_logits_ith(ctx, -1)[target];
        printf("  F  online ridge update moves the corrected token's logit %.2f -> %.2f (target %.2f): ",
                before, after, m.temperature);
        assert(std::fabs(after - m.temperature) < 0.1f * m.temperature);
        printf("ok\n");
        llama_free(ctx);
        llama_model_free(lm);
    }

    std::filesystem::remove(path);
    llama_backend_free();
    printf("test-esn-scratch: PASSED (A..F)\n");
    return 0;
}
