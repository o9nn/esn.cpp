// Checks examples/esn-scratch, the ESN written on the C++11 standard library
// alone, against known answers, against ggml's formats, and against
// llama.cpp's ESN graph and llama_esn_* API:
//   A  spectral radius of matrices whose eigenvalues are known
//   B  ridge regression solves the normal equations; a singular system is refused
//   C  F16 / Q8_0 / Q4_0 storage is byte-identical to ggml's; half floats too
//   D  training and inference do not depend on the number of threads
//   E  llama.cpp computes the same logits: every activation, feedback, bias,
//      every reservoir type, no input table, a non-byte vocabulary, and files
//      quantized by llama.cpp
//   F  damaged and unsupported files are errors
//   G  RLS training reaches the ridge solution; SGD training learns
//   H  online readout adaptation matches llama_esn_*: logits and return codes
//   I  sequences: batches, copies, and state save/restore
//   J  the infer-train loop lowers the loss on a repeated pattern
//   K  JSON configs round-trip, and bad ones are refused

#ifdef NDEBUG
#undef NDEBUG
#endif

#include "../examples/esn-scratch/esn-scratch.h"

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cassert>
#include <filesystem>

using namespace esn_scratch;

static std::string tmp(const char * name) {
    return (std::filesystem::temp_directory_path() / name).string();
}

static std::vector<int32_t> make_text(size_t n, uint64_t seed) {
    static const char * const words[] = { "echo ", "state ", "network ", "reservoir ", "readout. ", "the ", "a ", "ridge " };
    rng gen(seed);
    std::string s;
    while (s.size() < n) {
        s += words[gen.next() % 8];
    }
    return std::vector<int32_t>(s.begin(), s.begin() + (std::ptrdiff_t) n);
}

static bool load_throws(const std::string & path) {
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

static llama_model * load_llama(const std::string & path) {
    ggml_backend_dev_t none[] = { nullptr };
    llama_model_params mp = llama_model_default_params();
    mp.devices         = none;  // CPU: the rounding esn-scratch reproduces
    mp.use_extra_bufts = false; // repacked kernels round activations their own way
    llama_model * lm = llama_model_load_from_file(path.c_str(), mp);
    assert(lm);
    return lm;
}

static llama_context * llama_ctx(llama_model * lm, uint32_t n_seq = 1) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx     = 4096;
    cp.n_batch   = 4096;
    cp.n_seq_max = n_seq;
    llama_context * ctx = llama_init_from_model(lm, cp);
    assert(ctx);
    return ctx;
}

static float max_rel(const float * a, const float * b, size_t n) {
    float d = 0.0f, top = 1e-30f;
    for (size_t i = 0; i < n; ++i) {
        d   = std::max(d, std::fabs(a[i] - b[i]));
        top = std::max(top, std::fabs(b[i]));
    }
    return d / top;
}

static double bits(const float * z, size_t n, int32_t y) { return nll_bits(z, n, y, 1.0); }

static model small_model(uint32_t act, bool extras, uint32_t res_type, uint64_t seed, uint32_t n_res = 128) {
    model m;
    m.cfg.n_res            = n_res;
    m.cfg.n_embd           = 32;
    m.cfg.act              = act;
    m.cfg.use_bias         = extras;
    m.cfg.feedback_scaling = extras ? 0.5f : 0.0f;
    m.cfg.res_type         = res_type;
    m.init(seed, nullptr);
    return m;
}

// Steps the model on `tokens` in esn-scratch and in llama.cpp (one token at
// a time). Returns the largest relative logit difference over the first
// `exact_steps` steps; bits/token of each over all of them in *bits_*.
static float compare_llama(const model & m, const std::string & path, const std::vector<int32_t> & tokens,
                           size_t exact_steps, double * bits_scratch, double * bits_llama) {
    llama_model   * lm  = load_llama(path);
    llama_context * ctx = llama_ctx(lm);
    context sc(m, 2);
    const size_t V = m.cfg.n_vocab;
    float worst = 0.0f;
    double bs = 0.0, bl = 0.0;
    for (size_t t = 0; t + 1 < tokens.size(); ++t) {
        llama_token tok = tokens[t];
        assert(llama_decode(ctx, llama_batch_get_one(&tok, 1)) == 0);
        const float * lz = llama_get_logits_ith(ctx, -1);
        const std::vector<float> & z = sc.decode(0, tokens[t]);
        if (t < exact_steps) {
            worst = std::max(worst, max_rel(z.data(), lz, V));
        }
        bs += bits(z.data(), V, tokens[t + 1]);
        bl += bits(lz, V, tokens[t + 1]);
    }
    *bits_scratch = bs / (double) (tokens.size() - 1);
    *bits_llama   = bl / (double) (tokens.size() - 1);
    llama_free(ctx);
    llama_model_free(lm);
    return worst;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    ggml_backend_load_all();
    const std::string path  = tmp("test-esn-scratch.gguf");
    const std::string path2 = tmp("test-esn-scratch-2.gguf");
    thread_pool pool3(3);

    // A
    {
        // a cyclic shift scaled by 0.7: every eigenvalue has modulus 0.7
        const size_t n = 50;
        std::vector<float> A(n * n, 0.0f);
        for (size_t i = 0; i < n; ++i) {
            A[i * n + (i + 1) % n] = 0.7f;
        }
        const double shift = spectral_radius(sparse_matrix::from_dense(A.data(), n, n), &pool3);
        // triangular with a coupled 2x2 block: 1 +- 2i outweighs the diagonal
        std::vector<float> B(n * n, 0.0f);
        rng gen(3);
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = i + 1; j < n; ++j) {
                B[i * n + j] = (float) (0.1 * gen.normal());
            }
            B[i * n + i] = 0.02f * (float) i;
        }
        B[7 * n + 7] = 1.0f; B[7 * n + 8] = -2.0f;
        B[8 * n + 7] = 2.0f; B[8 * n + 8] =  1.0f;
        const double block = spectral_radius(sparse_matrix::from_dense(B.data(), n, n), nullptr);
        const float  m3    = -3.0f;
        const double one   = spectral_radius(sparse_matrix::from_dense(&m3, 1, 1), nullptr);
        printf("  A  spectral radius: %.9f (0.7), %.9f (sqrt 5), %g (3): ", shift, block, one);
        assert(std::fabs(shift - 0.7) < 1e-6 && std::fabs(block - std::sqrt(5.0)) < 1e-6 && one == 3.0);
        printf("ok\n");
    }

    // B
    {
        const size_t R = 150, n = 400, V = 256; // more than two Cholesky blocks
        const double lambda = 0.5;
        rng gen(5);
        std::vector<float>   X(n * R);
        std::vector<int32_t> y(n);
        for (auto & v : X) { v = (float) gen.normal(); }
        for (auto & v : y) { v = (int32_t) (gen.next() % V); }
        normal_equations eq(R, V);
        eq.accumulate(X, y, &pool3);
        std::vector<float> W;
        assert(eq.solve(lambda, &pool3, W));
        // gradient of |Y - X W^T|^2 + lambda |W|^2 at the solution
        double worst = 0.0;
        for (size_t k = 0; k < V; ++k) {
            std::vector<double> grad(R);
            for (size_t i = 0; i < R; ++i) {
                grad[i] = lambda * W[k * R + i];
            }
            for (size_t t = 0; t < n; ++t) {
                const double err = (double) dot(&W[k * R], &X[t * R], R) - (y[t] == (int32_t) k ? 1.0 : 0.0);
                for (size_t i = 0; i < R; ++i) {
                    grad[i] += err * X[t * R + i];
                }
            }
            for (double g : grad) {
                worst = std::max(worst, std::fabs(g));
            }
        }
        normal_equations thin(R, V); // fewer samples than features, and a lambda below rounding
        thin.accumulate(std::vector<float>(X.begin(), X.begin() + 10 * R), std::vector<int32_t>(y.begin(), y.begin() + 10), nullptr);
        const bool refused = !thin.solve(1e-30, nullptr, W);
        printf("  B  ridge gradient at the solution %.2g, singular system refused: ", worst);
        assert(worst < 1e-3 && refused);
        printf("ok\n");
    }

    // C
    {
        rng gen(7);
        const size_t n = 32 * 256;
        std::vector<float> x(n);
        for (size_t i = 0; i < n; ++i) {
            x[i] = (float) (gen.normal() * (gen.uniform() < 0.2 ? 3.0 : 0.0)); // zero blocks included
        }
        for (uint32_t t : { (uint32_t) TYPE_F16, (uint32_t) TYPE_Q8_0, (uint32_t) TYPE_Q4_0 }) {
            std::vector<uint8_t> a(row_bytes(t, n)), b(a.size());
            quantize_row(t, x.data(), n, a.data());
            ggml_quantize_chunk((ggml_type) t, x.data(), b.data(), 0, 1, (int64_t) n, nullptr);
            assert(a == b);
            std::vector<float> da(n), db(n);
            dequantize_row(t, a.data(), n, da.data());
            ggml_get_type_traits((ggml_type) t)->to_float(a.data(), db.data(), (int64_t) n);
            assert(da == db);
        }
        size_t bad = 0;
        for (uint32_t h = 0; h < 65536; ++h) {
            const float f = fp16_to_fp32((uint16_t) h);
            if (!std::isnan(f)) {
                bad += fp32_to_fp16(f) != h || ggml_fp16_to_fp32((ggml_fp16_t) h) != f;
            }
        }
        for (int i = 0; i < 1000000; ++i) {
            const uint32_t u = (uint32_t) gen.next();
            float f;
            std::memcpy(&f, &u, sizeof(f));
            if (!std::isnan(f)) {
                bad += fp32_to_fp16(f) != ggml_fp32_to_fp16(f);
            }
        }
        printf("  C  f16 / q8_0 / q4_0 bytes as ggml's, half floats on every input: ");
        assert(bad == 0);
        printf("ok\n");
    }

    const std::vector<int32_t> text = make_text(12000, 1);
    const std::vector<int32_t> test = make_text(400, 2);
    train_params tp;
    tp.seq_len = 128;
    tp.verbose = false;

    // D
    {
        thread_pool pool1(1);
        thread_pool * pools[] = { &pool1, &pool3 };
        std::vector<float> ridge[2], rls[2], sgd[2], logits[2];
        for (int i = 0; i < 2; ++i) {
            model m = small_model(TANH, true, TYPE_Q8_0, 9, 96);
            train(m, text, tp, pools[i]);
            ridge[i] = m.readout_floats();
            online_train_params op;
            model r = small_model(TANH, false, TYPE_F32, 9, 64);
            train_online(r, text, tp, op, pools[i]);
            rls[i] = r.readout_floats();
            op.rls = false;
            op.learning_rate = 1e-3;
            model s = small_model(TANH, false, TYPE_F32, 9, 64);
            train_online(s, text, tp, op, pools[i]);
            sgd[i] = s.readout_floats();
            context ctx(m, pools[i]->size());
            for (size_t t = 0; t < test.size(); ++t) {
                const std::vector<float> & z = ctx.decode(0, test[t]);
                logits[i].insert(logits[i].end(), z.begin(), z.end());
            }
        }
        printf("  D  same models and logits on 1 and 3 threads: ");
        assert(ridge[0] == ridge[1] && rls[0] == rls[1] && sgd[0] == sgd[1] && logits[0] == logits[1]);
        printf("ok\n");
    }

    // E
    {
        const char * const names[] = { "tanh", "sigmoid", "leaky_relu" };
        std::vector<int32_t> long_test = make_text(2000, 3);
        for (uint32_t act : { (uint32_t) TANH, (uint32_t) SIGMOID, (uint32_t) LEAKY_RELU }) {
            for (bool extras : { false, true }) {
                model m = small_model(act, extras, TYPE_F32, 11);
                train(m, text, tp, nullptr);
                const eval_result r = evaluate(m, test);
                save_gguf(m, path);
                const model back = load_gguf(path);
                assert(back.readout_floats() == m.readout_floats() && back.drive == m.drive && back.w_res.sparse.val == m.w_res.sparse.val);
                double bs, bl;
                const float d = compare_llama(back, path, test, test.size(), &bs, &bl);
                printf("  E  %-10s%s %.3f bits/token, logits differ by %.2g: ", names[act], extras ? " + feedback + bias:" : ":", r.bits, d);
                assert(r.bits < 3.0 && d < 1e-4f);
                printf("ok\n");
            }
        }
        // Rounding the state to Q8_0 or F16 is a step function: a one-ulp
        // difference (another tanh, another summation order) that lands on a
        // rounding boundary moves a state element by a whole step, and the
        // trajectories part, as they do between ggml on two CPUs. Each step
        // agrees; over many steps the loss does.
        for (uint32_t t : { (uint32_t) TYPE_F16, (uint32_t) TYPE_Q8_0, (uint32_t) TYPE_Q4_0 }) {
            model m = small_model(TANH, true, t, 12);
            train(m, text, tp, nullptr);
            save_gguf(m, path);
            double bs, bl;
            const float d = compare_llama(load_gguf(path), path, long_test, 3, &bs, &bl);
            printf("  E  %s reservoir: first steps differ by %.2g, %.4f vs %.4f bits/token: ", type_name(t), d, bs, bl);
            assert(d < 1e-5f && std::fabs(bs - bl) < 0.02);
            printf("ok\n");
        }
        // the drive computed from W_in, the embeddings, biases and feedback
        {
            model m = small_model(SIGMOID, true, TYPE_F32, 13);
            train(m, text, tp, nullptr);
            save_gguf(m, path, false);
            double bs, bl;
            const float d = compare_llama(load_gguf(path), path, test, test.size(), &bs, &bl);
            printf("  E  no input table: logits differ by %.2g: ", d);
            assert(d < 1e-4f);
            printf("ok\n");
        }
        // raw token IDs, 300 of them
        {
            model m;
            m.cfg.n_vocab        = 300;
            m.cfg.byte_tokenizer = false;
            m.cfg.n_res          = 96;
            m.cfg.n_embd         = 16;
            m.init(14, nullptr);
            std::vector<int32_t> ids(6000);
            rng gen(15);
            for (size_t i = 0; i < ids.size(); ++i) {
                ids[i] = i % 3 == 2 ? (ids[i - 1] + ids[i - 2]) % 300 : (int32_t) (gen.next() % 300);
            }
            train(m, ids, tp, nullptr);
            save_gguf(m, path);
            double bs, bl;
            const std::vector<int32_t> probe(ids.begin(), ids.begin() + 300);
            const float d = compare_llama(load_gguf(path), path, probe, probe.size(), &bs, &bl);
            printf("  E  300 raw token IDs: logits differ by %.2g: ", d);
            assert(d < 1e-4f && load_gguf(path).cfg.n_vocab == 300 && !load_gguf(path).cfg.byte_tokenizer);
            printf("ok\n");
        }
        // every tensor quantized by llama.cpp
        for (llama_ftype ft : { LLAMA_FTYPE_MOSTLY_Q8_0, LLAMA_FTYPE_MOSTLY_Q4_0 }) {
            model m = small_model(TANH, true, TYPE_F32, 16);
            train(m, text, tp, nullptr);
            save_gguf(m, path);
            llama_model_quantize_params qp = llama_model_quantize_default_params();
            qp.ftype = ft;
            assert(llama_model_quantize(path.c_str(), path2.c_str(), &qp) == 0);
            const model q = load_gguf(path2);
            double bs, bl;
            const float d = compare_llama(q, path2, long_test, 3, &bs, &bl);
            printf("  E  quantized by llama.cpp (W_res %s, W_out %s): first steps differ by %.2g, %.4f vs %.4f bits/token: ",
                    type_name(q.w_res.type), type_name(q.w_out.type), d, bs, bl);
            assert(d < 1e-5f && std::fabs(bs - bl) < 0.02);
            printf("ok\n");
        }
    }

    // F
    {
        model m = small_model(TANH, true, TYPE_Q4_0, 17);
        train(m, text, tp, nullptr);
        save_gguf(m, path);
        const std::vector<uint8_t> good = read_file(path);
        for (size_t keep : { (size_t) 0, (size_t) 3, (size_t) 20, (size_t) 900, good.size() / 2, good.size() - 64 }) {
            write_bytes(path, std::vector<uint8_t>(good.begin(), good.begin() + (std::ptrdiff_t) keep));
            assert(load_throws(path));
        }
        std::vector<uint8_t> bad = good;
        bad[4] = 2; // version
        write_bytes(path, bad);
        assert(load_throws(path));
        const std::string name = "esn_output_weights.weight";
        const auto at = std::search(good.begin(), good.end(), name.begin(), name.end()) - good.begin();
        assert(at < (std::ptrdiff_t) good.size());
        bad = good;
        bad[at + name.size() + 4 + 16] = 12; // tensor type Q4_K
        write_bytes(path, bad);
        assert(load_throws(path));
        printf("  F  damaged and unsupported files are errors: ok\n");
    }

    // G
    {
        // RLS from W_init with P = I / lambda and no forgetting is the ridge
        // solution pulled toward W_init
        train_params p = tp;
        p.val_fraction = 0.0;
        p.calibrate    = false;
        p.washout      = 8;
        model m = small_model(TANH, false, TYPE_F32, 18, 48);
        const std::vector<float> w_init = m.readout_floats();
        online_train_params op;
        op.reg = 0.5;
        const std::vector<int32_t> part(text.begin(), text.begin() + 2000);
        train_online(m, part, p, op, &pool3);
        normal_equations eq(48, 256);
        std::vector<float>   X;
        std::vector<int32_t> y;
        const size_t n_seq = (part.size() - 1) / p.seq_len;
        detail::collect(m, part, p, 0, n_seq, X, y, nullptr);
        eq.accumulate(X, y, nullptr);
        std::vector<float> closed;
        assert(eq.solve(op.reg, nullptr, closed, &w_init));
        const float d = max_rel(m.readout_floats().data(), closed.data(), closed.size());

        op.rls = false;
        op.learning_rate = 1e-3;
        model s = small_model(TANH, false, TYPE_F32, 18, 96);
        const train_result r = train_online(s, text, tp, op, nullptr);
        printf("  G  RLS vs closed-form ridge %.2g; SGD held out %.3f bits/token: ", d, r.val_bits);
        assert(d < 1e-3f && r.val_bits < 4.0 && s.temperature == 0.0f);
        printf("ok\n");
    }

    // H
    {
        model m = small_model(TANH, true, TYPE_F32, 19);
        train(m, text, tp, nullptr);
        m.online.enabled = true;
        m.online.reg     = 2.0f;
        save_gguf(m, path);
        llama_model * lm = load_llama(path);
        const model   sm = load_gguf(path);
        const std::vector<int32_t> prompt(test.begin(), test.begin() + 40);
        const int32_t targets[] = { 'Z', 'q', 'x' };
        float worst = 0.0f;
        for (uint32_t mode = 0; mode < 3; ++mode) {
            llama_context * lc = llama_ctx(lm);
            context sc(sm, 2);
            llama_esn_online_params lp = llama_esn_model_online_params(lm);
            online_params           op = online_params::from(sm.online);
            lp.update_mode = op.update_mode = mode;
            lp.learning_rate = op.learning_rate = 0.05f;
            lp.decay_rate    = op.decay_rate    = mode == 1 ? 0.01f : 0.0f;
            for (int round = 0; round < 3; ++round) {
                llama_memory_clear(llama_get_memory(lc), true);
                sc.seq_rm(0);
                std::vector<float> lz, z;
                for (size_t t = 0; t < prompt.size(); ++t) {
                    llama_token tok = prompt[t];
                    assert(llama_decode(lc, llama_batch_get_one(&tok, 1)) == 0);
                    lz.assign(llama_get_logits_ith(lc, -1), llama_get_logits_ith(lc, -1) + 256);
                    z = sc.decode(0, prompt[t]);
                }
                worst = std::max(worst, max_rel(z.data(), lz.data(), 256));
                // one event of two positions, one of weight 0.5 (confidence)
                const int32_t two[] = { targets[round], 'k' };
                llama_esn_feedback_event le[] = { { LLAMA_ESN_FEEDBACK_CORRECTION, 0, 30, 0.0f, two, 2 },
                                                  { LLAMA_ESN_FEEDBACK_CONFIDENCE, 0, 35, 0.5f, &targets[2], 1 } };
                feedback_event           se[] = { { FEEDBACK_CORRECTION, 0, 30, 0.0f, two, 2 },
                                                  { FEEDBACK_CONFIDENCE, 0, 35, 0.5f, &targets[2], 1 } };
                assert(llama_esn_submit_feedback(lc, le, 2) == 0 && sc.submit_feedback(se, 2) == 0);
                assert(llama_esn_update_readout(lc, &lp) == 2 && sc.update_readout(op) == 2);
            }
            llama_esn_reset_adaptation(lc);
            sc.reset_adaptation();
            assert(sc.readout() == nullptr);
            llama_free(lc);
        }
        // return codes
        llama_context * lc = llama_ctx(lm);
        context sc(sm, 1);
        auto both = [&](const llama_esn_feedback_event & le, const feedback_event & se) {
            const int32_t a = llama_esn_submit_feedback(lc, &le, 1), b = sc.submit_feedback(&se, 1);
            assert(a == b);
            return a;
        };
        const int32_t tz = 'z';
        assert(both({ LLAMA_ESN_FEEDBACK_CORRECTION, 0, 0, 0, &tz, 1 }, { FEEDBACK_CORRECTION, 0, 0, 0, &tz, 1 }) == ESN_ERR_INVALID);
        for (int i = 0; i < 70; ++i) {
            llama_token tok = test[i];
            llama_decode(lc, llama_batch_get_one(&tok, 1));
            sc.decode(0, test[i]);
        }
        assert(both({ LLAMA_ESN_FEEDBACK_LATENCY,    0, 3, 5.0f, &tz, 1 }, { FEEDBACK_LATENCY,    0, 3, 5.0f, &tz, 1 }) == ESN_ERR_INVALID);
        assert(both({ LLAMA_ESN_FEEDBACK_CONFIDENCE, 0, 3, 1.5f, &tz, 1 }, { FEEDBACK_CONFIDENCE, 0, 3, 1.5f, &tz, 1 }) == ESN_ERR_INVALID);
        assert(both({ LLAMA_ESN_FEEDBACK_CORRECTION, 0, 70, 0, &tz, 1 },  { FEEDBACK_CORRECTION, 0, 70, 0, &tz, 1 }) == ESN_ERR_INVALID);
        std::vector<int32_t> many(65, 'z');
        assert(both({ LLAMA_ESN_FEEDBACK_CORRECTION, 0, 0, 0, many.data(), 65 }, { FEEDBACK_CORRECTION, 0, 0, 0, many.data(), 65 }) == ESN_ERR_BUFFER_FULL);
        assert(both({ LLAMA_ESN_FEEDBACK_REWARD, 0, 5, -1.0f, &tz, 1 }, { FEEDBACK_REWARD, 0, 5, -1.0f, &tz, 1 }) == 0);
        llama_esn_online_params lp = llama_esn_model_online_params(lm);
        online_params           op = online_params::from(sm.online);
        assert(llama_esn_update_readout(lc, &lp) == ESN_ERR_NEGATIVE && sc.update_readout(op) == ESN_ERR_NEGATIVE);
        lp.update_mode = op.update_mode = 2;
        assert(llama_esn_update_readout(lc, &lp) == 1 && sc.update_readout(op) == 1);
        // the same position twice and a lambda below rounding: singular
        // (after a reset: the negative sample above is still in the window)
        llama_esn_reset_adaptation(lc);
        sc.reset_adaptation();
        assert(both({ LLAMA_ESN_FEEDBACK_CORRECTION, 0, 6, 0, &tz, 1 }, { FEEDBACK_CORRECTION, 0, 6, 0, &tz, 1 }) == 0);
        assert(both({ LLAMA_ESN_FEEDBACK_CORRECTION, 0, 6, 0, &tz, 1 }, { FEEDBACK_CORRECTION, 0, 6, 0, &tz, 1 }) == 0);
        lp.update_mode = op.update_mode = 0;
        lp.regularization = op.regularization = 1e-30f;
        assert(llama_esn_update_readout(lc, &lp) == ESN_ERR_SINGULAR && sc.update_readout(op) == ESN_ERR_SINGULAR);
        lp.update_mode = op.update_mode = 3;
        assert(llama_esn_update_readout(lc, &lp) == ESN_ERR_INVALID && sc.update_readout(op) == ESN_ERR_INVALID);
        llama_free(lc);
        llama_model_free(lm);
        // an SGD-trained readout has no least-squares scale
        model s = small_model(TANH, false, TYPE_F32, 20, 64);
        online_train_params sgd;
        sgd.rls = false;
        train_online(s, text, tp, sgd, nullptr);
        s.online.enabled = true;
        s.online.mode    = 2;
        context ss(s, 1);
        ss.decode(0, 'a');
        const feedback_event ev = { FEEDBACK_CORRECTION, 0, 0, 0, &tz, 1 };
        online_params rp = online_params::from(s.online);
        rp.update_mode = 0;
        assert(ss.submit_feedback(&ev, 1) == 0 && ss.update_readout(rp) == ESN_ERR_NO_SCALE);
        context plain(load_gguf(path).cfg.n_res ? small_model(TANH, false, TYPE_F32, 21, 32) : s, 1);
        assert(plain.submit_feedback(&ev, 1) == ESN_ERR_NOT_ADAPTIVE);
        printf("  H  adaptation as llama_esn_* (ridge, RLS, SGD): logits differ by %.2g, return codes agree: ", worst);
        assert(worst < 1e-4f);
        printf("ok\n");
    }

    // I
    {
        model m = small_model(LEAKY_RELU, true, TYPE_Q8_0, 22);
        train(m, text, tp, nullptr);
        m.online.enabled = true;
        // a batch of interleaved sequences equals each fed alone
        context a(m, 3), b(m, 1);
        std::vector<int32_t> seqs, toks;
        for (size_t i = 0; i < 90; ++i) {
            seqs.push_back((int32_t) (i % 3) * 7);
            toks.push_back(test[i]);
        }
        const std::vector<float> batched = a.decode_batch(seqs, toks);
        for (int32_t s : { 0, 7, 14 }) {
            for (size_t i = 0; i < 90; ++i) {
                if (seqs[i] == s) {
                    const std::vector<float> & z = b.decode(s, toks[i]);
                    assert(std::equal(z.begin(), z.end(), batched.begin() + (std::ptrdiff_t) (i * 256)));
                }
            }
        }
        // save, continue, restore, continue again: the same logits
        const std::string saved = a.state_get();
        std::vector<float> first;
        for (int i = 0; i < 20; ++i) {
            const std::vector<float> & z = a.decode(7, test[100 + i]);
            first.insert(first.end(), z.begin(), z.end());
        }
        const int32_t tz = 'z';
        const feedback_event ev = { FEEDBACK_CORRECTION, 7, a.pos_max(7), 0, &tz, 1 };
        assert(a.submit_feedback(&ev, 1) == 0);
        a.state_set(saved);
        assert(a.submit_feedback(&ev, 1) == ESN_ERR_INVALID); // recorded before the restore
        std::vector<float> again;
        for (int i = 0; i < 20; ++i) {
            const std::vector<float> & z = a.decode(7, test[100 + i]);
            again.insert(again.end(), z.begin(), z.end());
        }
        assert(first == again && a.pos_max(7) == 49 && a.pos_max(0) == 29);
        // a copied sequence continues like its source; one sequence's state moves alone
        a.seq_cp(0, 99);
        assert(a.decode(0, 'e') == a.decode(99, 'e'));
        context c(m, 1);
        c.seq_state_set(5, a.seq_state_get(14));
        assert(c.pos_max(5) == a.pos_max(14) && c.decode(5, 'x') == a.decode(14, 'x'));
        a.seq_rm(14);
        assert(a.pos_max(14) == -1);
        bool refused = false;
        try {
            c.state_set(saved.substr(0, saved.size() - 3));
        } catch (const std::runtime_error &) {
            refused = true;
        }
        assert(refused);
        printf("  I  batches, copies and state save/restore: ok\n");
    }

    // J
    {
        model m = small_model(TANH, false, TYPE_F32, 23, 128);
        train(m, text, tp, nullptr);
        online_metadata a;
        a.enabled = true;
        a.mode    = 2;
        a.lr      = 1e-3f;
        context fixed(m, 1), learner(m, 1, &a);
        // the training text's words in one fixed order it never had, again and again
        std::vector<int32_t> s;
        const std::string phrase = "ridge readout. the network a echo reservoir state ";
        while (s.size() < 3000) {
            s.insert(s.end(), phrase.begin(), phrase.end());
        }
        double bf = 0.0, bl = 0.0;
        const online_params op = online_params::from(a);
        for (size_t t = 0; t + 1 < s.size(); ++t) {
            const double f = bits(fixed.decode(0, s[t]).data(), 256, s[t + 1]);
            const double l = bits(learner.decode(0, s[t]).data(), 256, s[t + 1]);
            if (t >= s.size() / 2) {
                bf += f;
                bl += l;
            }
            const feedback_event ev = { FEEDBACK_CORRECTION, 0, (int32_t) t, 0, &s[t + 1], 1 };
            assert(learner.submit_feedback(&ev, 1) == 0);
            if (t % 16 == 15) {
                assert(learner.update_readout(op) > 0);
            }
        }
        const double n = (double) (s.size() - 1 - s.size() / 2);
        printf("  J  infer-train loop on a new word order, second half: %.3f -> %.3f bits/token: ", bf / n, bl / n);
        assert(bl < 0.7 * bf);
        printf("ok\n");
    }

    // K
    {
        config c;
        c.n_res = 77; c.act = SIGMOID; c.use_bias = true; c.byte_tokenizer = false; c.n_vocab = 1000; c.noise_level = 0.25f;
        config back;
        uint64_t seed = 0;
        double   reg  = -1.0;
        config_from_json(config_to_json(c, 9, 0.5), back, seed, reg);
        assert(back.n_res == 77 && back.act == SIGMOID && back.use_bias && !back.byte_tokenizer && back.n_vocab == 1000 &&
               back.noise_level == 0.25f && seed == 9 && reg == 0.5);
        reg = -1.0;
        config_from_json(config_to_json(c, 9, -1.0), back, seed, reg);
        assert(reg == -1.0);
        // as scripts/esn_training.py writes it
        config_from_json("{\"vocab_size\": 256, \"reservoir_size\": 64, \"leaking_rate\": 0.5, \"bidirectional\": false, "
                         "\"tokenizer\": \"byte\", \"regularization\": 1e-06}", back, seed, reg);
        assert(back.n_res == 64 && back.leaking_rate == 0.5f && reg == 1e-6);
        int refused = 0;
        const char * const bad[] = { "{\"bidirectional\": true}", "{\"reservoir\": 3}", "{\"reservoir_size\": -1}",
                                     "{\"seed\": 1,}", "{\"tokenizer\": \"bpe\"}", "{\"a\": [1]}", "{\"seed\": 1} x" };
        for (const char * b : bad) {
            try {
                config_from_json(b, back, seed, reg);
            } catch (const std::invalid_argument &) {
                ++refused;
            }
        }
        printf("  K  JSON configs round-trip; %d bad ones refused: ", refused);
        assert(refused == 7);
        printf("ok\n");
    }

    std::filesystem::remove(path);
    std::filesystem::remove(path2);
    llama_backend_free();
    printf("test-esn-scratch: PASSED (A..K)\n");
    return 0;
}
