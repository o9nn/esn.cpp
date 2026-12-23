// Train, run, adapt and evaluate Echo State Network language models with
// nothing but the C++11 standard library. See esn-scratch.h and README.md.

#include "esn-scratch.h"

#include <chrono>

using namespace esn_scratch;

static const char USAGE[] =
    "usage:\n"
    "  %s train    <data> <model.gguf> [options]   fit the readout (ridge, or --online RLS/SGD)\n"
    "  %s init     <model.gguf> [options]          random weights, untrained readout\n"
    "  %s generate <model.gguf> <prompt> [-n tokens] [--temp t] [--seed s]\n"
    "                                              [--state-in file] [--state-out file]\n"
    "  %s eval     <model.gguf> <data>\n"
    "  %s learn    <model.gguf> <data> [options]   predict each token, then learn it (infer-train loop)\n"
    "  %s bench    <model.gguf> [-n tokens]\n"
    "\n"
    "model options (train, init; default):\n"
    "  --config file          (none)    JSON config (scripts/esn_training.py keys); later options override it\n"
    "  --save-config file     (none)    write the resulting config\n"
    "  --vocab-size n         (256)\n"
    "  --tokenizer t          (byte)    byte, or none (raw token IDs)\n"
    "  --reservoir-size n     (1024)\n"
    "  --embedding-dim n      (512)\n"
    "  --context-length n     (2048)\n"
    "  --spectral-radius r    (0.95)    in (0, 1)\n"
    "  --sparsity c           (0.1)     fraction of nonzero reservoir weights (alias --connectivity)\n"
    "  --leaking-rate a       (0.3)     in (0, 1]\n"
    "  --input-scaling s      (1)\n"
    "  --feedback-scaling s   (0)       feed the emitted token back; 0 = off\n"
    "  --noise-level s        (0)       noise added to the reservoir while training\n"
    "  --activation f         (tanh)    tanh, sigmoid or leaky_relu\n"
    "  --use-bias             (off)     random reservoir bias\n"
    "  --outtype t            (f32)     W_res storage: f32, f16, q8_0, q4_0; the readout is trained on it\n"
    "  --no-input-table       (off)     do not store the per-token input drive\n"
    "  --seed s               (42)\n"
    "  --save-online-metadata (off)     let llama_esn_update_readout adapt the model, with:\n"
    "  --adapt-mode m         (as trained) ridge, rls or sgd (an untrained or SGD readout: sgd only)\n"
    "  --adapt-reg l          (1000)    its ridge/RLS lambda (small values overfit the newest samples)\n"
    "  --adapt-lr r           (1e-3)    its SGD step\n"
    "\n"
    "training options (train):\n"
    "  --data-format f        (bytes)   bytes, u16 or u32 (little-endian token IDs)\n"
    "  --seq-length n         (512)     tokens per training sequence\n"
    "  --washout n            (0)       steps per sequence not trained on\n"
    "  --n-sequences n        (all)\n"
    "  --val-fraction f       (0.1)     of the sequences, held out to pick lambda and the temperature\n"
    "  --reg-grid a,b,...     (0.001,0.01,0.1,1,10,100,1000)  ridge penalties (alias --lambdas)\n"
    "  --regularization l     (none)    one fixed ridge penalty instead\n"
    "  --no-calibrate         (off)     keep the raw least-squares outputs as logits\n"
    "  --online               (off)     train sample by sample instead of in closed form\n"
    "  --online-mode m        (rls)     rls or sgd\n"
    "  --forgetting-factor f  (1)       RLS, (0, 1]\n"
    "  --online-reg l         (1e-6)    RLS: P starts at I / l\n"
    "  --online-lr r          (1e-4)    SGD step\n"
    "  --weight-decay w       (0)       SGD\n"
    "\n"
    "learn options (default from the model's online metadata, else):\n"
    "  --mode m               (sgd)     ridge, rls or sgd\n"
    "  --every n              (16)      update the readout after this many tokens\n"
    "  --reg l  --lr r  --decay d  --window n  --buffer n\n"
    "  --save file                      write the model with the adapted readout\n"
    "\n"
    "all commands: --threads n (all cores; results do not depend on it)\n";

static double to_double(const std::string & s) {
    char * end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (s.empty() || end != s.c_str() + s.size() || !std::isfinite(v)) {
        throw std::invalid_argument("not a number: '" + s + "'");
    }
    return v;
}

static uint32_t to_count(const std::string & s) {
    const double v = to_double(s);
    if (v < 0.0 || v > 4294967295.0 || v != std::floor(v)) {
        throw std::invalid_argument("not a non-negative integer: '" + s + "'");
    }
    return (uint32_t) v;
}

static std::vector<double> to_list(const std::string & s) {
    std::vector<double> out;
    for (size_t b = 0; b <= s.size();) {
        const size_t e = std::min(s.find(',', b), s.size());
        out.push_back(to_double(s.substr(b, e - b)));
        b = e + 1;
    }
    return out;
}

// options after the positional arguments
struct options {
    std::vector<std::string> args;
    size_t                   i;

    options(char ** b, char ** e) : args(b, e), i(0) {}

    bool next(std::string & name) {
        if (i >= args.size()) {
            return false;
        }
        name = args[i++];
        return true;
    }
    std::string value() {
        if (i >= args.size()) {
            throw std::invalid_argument("missing value for " + args[i - 1]);
        }
        return args[i++];
    }
};

static int default_threads() {
    return (int) std::max(1u, std::thread::hardware_concurrency());
}

static std::vector<int32_t> read_tokens(const std::string & path, const std::string & format) {
    const std::vector<uint8_t> raw = read_file(path);
    if (format == "bytes") {
        return bytes_to_tokens(raw);
    }
    const size_t w = format == "u16" ? 2 : format == "u32" ? 4 : 0;
    if (w == 0) {
        throw std::invalid_argument("unknown data format '" + format + "' (bytes, u16 or u32)");
    }
    if (raw.size() % w != 0) {
        throw std::invalid_argument(path + ": the size is not a multiple of " + std::to_string(w) + " bytes");
    }
    std::vector<int32_t> out(raw.size() / w);
    for (size_t i = 0; i < out.size(); ++i) {
        uint32_t v = 0;
        for (size_t b = 0; b < w; ++b) {
            v |= (uint32_t) raw[i * w + b] << (8 * b);
        }
        if (v > 0x7fffffffu) {
            throw std::invalid_argument(path + ": token ID out of range");
        }
        out[i] = (int32_t) v;
    }
    return out;
}

static void write_text(const std::string & path, const std::string & text) {
    std::ofstream out(path.c_str(), std::ios::binary);
    out << text;
    out.close();
    if (!out) {
        throw std::runtime_error("cannot write " + path);
    }
}

static int cmd_build(const std::string * data_path, const std::string & out_path, options opt) {
    config              cfg;
    train_params        p;
    online_train_params op;
    uint64_t            seed           = 42;
    double              regularization = -1.0;
    bool                grid_given     = false;
    bool                online         = false;
    bool                save_online    = false;
    bool                input_table    = true;
    int                 n_threads      = default_threads();
    std::string         format         = "bytes", save_config;
    float               adapt_lr       = 1e-3f, adapt_reg = 1000.0f;
    int                 adapt_mode     = -1;

    std::string o;
    while (opt.next(o)) {
        if      (o == "--config") {
            const std::vector<uint8_t> text = read_file(opt.value());
            config_from_json(std::string(text.begin(), text.end()), cfg, seed, regularization);
        }
        else if (o == "--save-config")      { save_config          = opt.value(); }
        else if (o == "--vocab-size")       { cfg.n_vocab          = to_count(opt.value()); }
        else if (o == "--reservoir-size")   { cfg.n_res            = to_count(opt.value()); }
        else if (o == "--embedding-dim")    { cfg.n_embd           = to_count(opt.value()); }
        else if (o == "--context-length")   { cfg.n_ctx            = to_count(opt.value()); }
        else if (o == "--spectral-radius")  { cfg.spectral_radius  = (float) to_double(opt.value()); }
        else if (o == "--sparsity" || o == "--connectivity") { cfg.connectivity = (float) to_double(opt.value()); }
        else if (o == "--leaking-rate")     { cfg.leaking_rate     = (float) to_double(opt.value()); }
        else if (o == "--input-scaling")    { cfg.input_scaling    = (float) to_double(opt.value()); }
        else if (o == "--feedback-scaling") { cfg.feedback_scaling = (float) to_double(opt.value()); }
        else if (o == "--noise-level")      { cfg.noise_level      = (float) to_double(opt.value()); }
        else if (o == "--use-bias")         { cfg.use_bias         = true; }
        else if (o == "--seed")             { seed                 = to_count(opt.value()); }
        else if (o == "--threads")          { n_threads            = (int) std::min(1024u, std::max(1u, to_count(opt.value()))); }
        else if (o == "--activation") {
            const std::string a = opt.value();
            if      (a == "tanh")       { cfg.act = TANH; }
            else if (a == "sigmoid")    { cfg.act = SIGMOID; }
            else if (a == "leaky_relu") { cfg.act = LEAKY_RELU; }
            else { throw std::invalid_argument("unknown activation '" + a + "'"); }
        }
        else if (o == "--tokenizer") {
            const std::string t = opt.value();
            if (t != "byte" && t != "none") {
                throw std::invalid_argument("--tokenizer must be byte or none");
            }
            cfg.byte_tokenizer = t == "byte";
        }
        else if (o == "--outtype") {
            const std::string t = opt.value();
            if      (t == "f32")  { cfg.res_type = TYPE_F32; }
            else if (t == "f16")  { cfg.res_type = TYPE_F16; }
            else if (t == "q8_0") { cfg.res_type = TYPE_Q8_0; }
            else if (t == "q4_0") { cfg.res_type = TYPE_Q4_0; }
            else { throw std::invalid_argument("--outtype must be f32, f16, q8_0 or q4_0"); }
        }
        else if (o == "--bidirectional") {
            throw std::invalid_argument("--bidirectional is not supported: at position t a backward pass has already "
                                        "read token t+1, the readout's target, and inference runs forward only");
        }
        else if (o == "--no-input-table")       { input_table = false; }
        else if (o == "--save-online-metadata") { save_online = true; }
        else if (o == "--adapt-reg")            { adapt_reg   = (float) to_double(opt.value()); }
        else if (o == "--adapt-lr")             { adapt_lr    = (float) to_double(opt.value()); }
        else if (o == "--adapt-mode") {
            const std::string mode = opt.value();
            if      (mode == "ridge") { adapt_mode = 0; }
            else if (mode == "rls")   { adapt_mode = 1; }
            else if (mode == "sgd")   { adapt_mode = 2; }
            else { throw std::invalid_argument("--adapt-mode must be ridge, rls or sgd"); }
        }
        else if (data_path == nullptr) {
            throw std::invalid_argument("unknown option " + o + " (init takes no training options)");
        }
        else if (o == "--data-format")       { format          = opt.value(); }
        else if (o == "--seq-length")        { p.seq_len       = to_count(opt.value()); }
        else if (o == "--washout")           { p.washout       = to_count(opt.value()); }
        else if (o == "--n-sequences")       { p.max_sequences = to_count(opt.value()); }
        else if (o == "--val-fraction")      { p.val_fraction  = to_double(opt.value()); }
        else if (o == "--reg-grid" || o == "--lambdas") { p.lambdas = to_list(opt.value()); grid_given = true; }
        else if (o == "--regularization")    { regularization  = to_double(opt.value()); }
        else if (o == "--no-calibrate")      { p.calibrate     = false; }
        else if (o == "--online")            { online          = true; }
        else if (o == "--online-mode") {
            const std::string mode = opt.value();
            if (mode != "rls" && mode != "sgd") {
                throw std::invalid_argument("--online-mode must be rls or sgd");
            }
            op.rls = mode == "rls";
        }
        else if (o == "--forgetting-factor") { op.forgetting_factor = to_double(opt.value()); }
        else if (o == "--online-reg")        { op.reg           = to_double(opt.value()); }
        else if (o == "--online-lr")         { op.learning_rate = to_double(opt.value()); }
        else if (o == "--weight-decay")      { op.weight_decay  = to_double(opt.value()); }
        else { throw std::invalid_argument("unknown option " + o); }
    }
    if (regularization >= 0.0 && !grid_given) {
        p.lambdas.assign(1, regularization);
    }
    cfg.validate();
    if (!save_config.empty()) {
        write_text(save_config, config_to_json(cfg, seed, grid_given ? -1.0 : regularization));
    }

    std::vector<int32_t> tokens;
    if (data_path) {
        if (cfg.byte_tokenizer && format != "bytes") {
            throw std::invalid_argument("the byte tokenizer reads bytes: use --data-format bytes or --tokenizer none");
        }
        tokens = read_tokens(*data_path, format);
    }

    thread_pool pool(n_threads);
    model m;
    m.cfg = cfg;
    const double radius = m.init(seed, &pool);
    fprintf(stderr, "reservoir: %u neurons (%s), %zu connections, spectral radius %.4f -> %.4g\n",
            m.cfg.n_res, type_name(m.cfg.res_type), m.w_res.nonzeros(), radius, m.cfg.spectral_radius);

    if (data_path) {
        train_result r;
        if (online) {
            r = train_online(m, tokens, p, op, &pool);
            printf("%s: %zu samples", op.rls ? "RLS" : "SGD", r.n_train);
        } else {
            r = train(m, tokens, p, &pool);
            printf("ridge, lambda %g: %zu samples", r.lambda, r.n_train);
        }
        if (p.val_fraction > 0.0) {
            printf(", held out: %.4f bits/token, accuracy %.4f", r.val_bits, r.val_acc);
        }
        printf("\n");
    }
    if (save_online) {
        m.online.enabled  = true;
        m.online.mode     = adapt_mode >= 0 ? (uint32_t) adapt_mode : !data_path ? 2 : online ? (op.rls ? 1 : 2) : 0;
        m.online.lr       = adapt_lr;
        m.online.reg      = adapt_reg;
        m.online.decay    = (float) (1.0 - op.forgetting_factor);
        m.online.buf_size = 64;
        m.online.window   = 256;
        m.online.freeze   = true;
    }
    save_gguf(m, out_path, input_table);
    printf("wrote %s\n", out_path.c_str());
    return 0;
}

static void require_bytes(const model & m) {
    if (m.cfg.n_vocab != 256) {
        throw std::invalid_argument("this command reads text as bytes and needs a model with 256 tokens");
    }
}

static int cmd_generate(const std::string & model_path, const std::string & prompt, options opt) {
    uint32_t    n = 200, seed = 42;
    double      temp = 0.8;
    int         n_threads = default_threads();
    std::string state_in, state_out;
    std::string o;
    while (opt.next(o)) {
        if      (o == "-n")          { n         = to_count(opt.value()); }
        else if (o == "--temp")      { temp      = to_double(opt.value()); }
        else if (o == "--seed")      { seed      = to_count(opt.value()); }
        else if (o == "--threads")   { n_threads = (int) std::min(1024u, std::max(1u, to_count(opt.value()))); }
        else if (o == "--state-in")  { state_in  = opt.value(); }
        else if (o == "--state-out") { state_out = opt.value(); }
        else { throw std::invalid_argument("unknown option " + o); }
    }
    if (temp < 0.0 || (prompt.empty() && state_in.empty())) {
        throw std::invalid_argument("need --temp >= 0, and a prompt or --state-in");
    }
    const model m = load_gguf(model_path);
    require_bytes(m);
    context ctx(m, n_threads);
    if (!state_in.empty()) {
        const std::vector<uint8_t> s = read_file(state_in);
        ctx.state_set(std::string(s.begin(), s.end()));
    }
    rng gen(seed);
    std::vector<float> z;
    for (size_t i = 0; i < prompt.size(); ++i) {
        z = ctx.decode(0, (uint8_t) prompt[i]);
    }
    if (z.empty()) {
        throw std::invalid_argument("a restored state carries no logits: give a prompt to continue from");
    }
    fwrite(prompt.data(), 1, prompt.size(), stdout);
    for (uint32_t i = 0; i < n; ++i) {
        size_t pick = (size_t) (std::max_element(z.begin(), z.end()) - z.begin());
        if (temp > 0.0) {
            const double top = z[pick];
            std::vector<double> w(z.size());
            double sum = 0.0;
            for (size_t k = 0; k < z.size(); ++k) {
                w[k] = std::exp((z[k] - top) / temp);
                sum += w[k];
            }
            double u = gen.uniform() * sum;
            for (size_t k = 0; k < z.size(); ++k) {
                u -= w[k];
                if (u < 0.0) {
                    pick = k;
                    break;
                }
            }
        }
        fputc((int) pick, stdout);
        fflush(stdout);
        z = ctx.decode(0, (int32_t) pick);
    }
    fputc('\n', stdout);
    if (!state_out.empty()) {
        write_text(state_out, ctx.state_get());
    }
    return 0;
}

static int cmd_eval(const std::string & model_path, const std::string & data_path, options opt) {
    int         n_threads = default_threads();
    std::string format = "bytes";
    std::string o;
    while (opt.next(o)) {
        if      (o == "--threads")     { n_threads = (int) std::min(1024u, std::max(1u, to_count(opt.value()))); }
        else if (o == "--data-format") { format    = opt.value(); }
        else { throw std::invalid_argument("unknown option " + o); }
    }
    const model m = load_gguf(model_path);
    const eval_result r = evaluate(m, read_tokens(data_path, format), n_threads);
    printf("%zu tokens: %.4f bits/token, accuracy %.4f (uniform: %.4f bits)\n",
           r.n, r.bits, r.accuracy, std::log2((double) m.cfg.n_vocab));
    return 0;
}

static int cmd_learn(const std::string & model_path, const std::string & data_path, options opt) {
    const model m = load_gguf(model_path);
    online_metadata a = m.online;
    if (!a.enabled) {
        a = online_metadata();
        a.enabled = true;
        a.mode    = 2;
        a.lr      = 1e-3f;
        a.reg     = 1000.0f; // for --mode ridge or rls
    }
    uint32_t    every = 16;
    int         n_threads = default_threads();
    std::string format = "bytes", save;
    std::string o;
    while (opt.next(o)) {
        if (o == "--mode") {
            const std::string mode = opt.value();
            if      (mode == "ridge") { a.mode = 0; }
            else if (mode == "rls")   { a.mode = 1; }
            else if (mode == "sgd")   { a.mode = 2; }
            else { throw std::invalid_argument("--mode must be ridge, rls or sgd"); }
        }
        else if (o == "--every")       { every      = to_count(opt.value()); }
        else if (o == "--reg")         { a.reg      = (float) to_double(opt.value()); }
        else if (o == "--lr")          { a.lr       = (float) to_double(opt.value()); }
        else if (o == "--decay")       { a.decay    = (float) to_double(opt.value()); }
        else if (o == "--window")      { a.window   = to_count(opt.value()); }
        else if (o == "--buffer")      { a.buf_size = to_count(opt.value()); }
        else if (o == "--save")        { save       = opt.value(); }
        else if (o == "--data-format") { format     = opt.value(); }
        else if (o == "--threads")     { n_threads  = (int) std::min(1024u, std::max(1u, to_count(opt.value()))); }
        else { throw std::invalid_argument("unknown option " + o); }
    }
    if (every < 1 || every > a.buf_size) {
        throw std::invalid_argument("--every must be in [1, --buffer]");
    }
    const std::vector<int32_t> tokens = read_tokens(data_path, format);
    check_tokens(m, tokens);
    if (tokens.size() < 2) {
        throw std::invalid_argument("need at least 2 tokens");
    }
    const online_params params = online_params::from(a);
    const size_t n = tokens.size() - 1, quarter = std::max<size_t>(1, n / 4);

    // the same stream, read by the fixed model and by one that learns
    context fixed(m, n_threads), learner(m, n_threads, &a);
    double  sum_fixed[4] = {}, sum_learn[4] = {};
    size_t  count[4] = {};
    for (size_t t = 0; t < n; ++t) {
        const size_t q = std::min<size_t>(3, t / quarter);
        sum_fixed[q] += nll_bits(fixed.decode(0, tokens[t]).data(), m.cfg.n_vocab, tokens[t + 1], 1.0);
        sum_learn[q] += nll_bits(learner.decode(0, tokens[t]).data(), m.cfg.n_vocab, tokens[t + 1], 1.0);
        ++count[q];
        const feedback_event ev = { FEEDBACK_CORRECTION, 0, (int32_t) t, 0.0f, &tokens[t + 1], 1 };
        int32_t rc = learner.submit_feedback(&ev, 1);
        if (rc == 0 && ((t + 1) % every == 0 || t + 1 == n)) {
            rc = learner.update_readout(params);
        }
        if (rc < 0) {
            throw std::runtime_error("adaptation failed (" + std::to_string(rc) + "): " + learner.last_error());
        }
    }
    static const char * const mode_names[] = { "ridge", "RLS", "SGD" };
    printf("%zu tokens, %s update every %u (bits/token):\n", n, mode_names[a.mode], every);
    printf("  %-12s %10s %10s\n", "part", "fixed", "learning");
    double tf = 0.0, tl = 0.0;
    for (int q = 0; q < 4; ++q) {
        if (count[q]) {
            printf("  quarter %d    %10.4f %10.4f\n", q + 1, sum_fixed[q] / count[q], sum_learn[q] / count[q]);
        }
        tf += sum_fixed[q];
        tl += sum_learn[q];
    }
    printf("  all          %10.4f %10.4f\n", tf / n, tl / n);
    if (!save.empty()) {
        model adapted = m;
        if (learner.readout()) {
            adapted.w_out = matrix::make(TYPE_F32, m.cfg.n_vocab, m.cfg.n_res, learner.readout());
        }
        adapted.online = a;
        save_gguf(adapted, save);
        printf("wrote %s\n", save.c_str());
    }
    return 0;
}

static int cmd_bench(const std::string & model_path, options opt) {
    uint32_t n = 2000;
    int      n_threads = default_threads();
    std::string o;
    while (opt.next(o)) {
        if      (o == "-n")        { n         = std::max(1u, to_count(opt.value())); }
        else if (o == "--threads") { n_threads = (int) std::min(1024u, std::max(1u, to_count(opt.value()))); }
        else { throw std::invalid_argument("unknown option " + o); }
    }
    const model m = load_gguf(model_path);
    typedef std::chrono::steady_clock clock;
    context ctx(m, n_threads);
    rng gen(1);
    clock::time_point t0 = clock::now();
    for (uint32_t i = 0; i < n; ++i) {
        ctx.decode(0, (int32_t) (gen.next() % m.cfg.n_vocab));
    }
    const double one = std::chrono::duration<double>(clock::now() - t0).count();
    const size_t n_seq = (size_t) std::max(2, n_threads);
    std::vector<int32_t> seqs, toks;
    for (uint32_t i = 0; i < n; ++i) {
        seqs.push_back((int32_t) (i % n_seq));
        toks.push_back((int32_t) (gen.next() % m.cfg.n_vocab));
    }
    context ctx2(m, n_threads);
    t0 = clock::now();
    ctx2.decode_batch(seqs, toks);
    const double many = std::chrono::duration<double>(clock::now() - t0).count();
    printf("reservoir %u (%s, %zu connections), vocabulary %u, %d threads\n",
           m.cfg.n_res, type_name(m.w_res.type), m.w_res.nonzeros(), m.cfg.n_vocab, n_threads);
    printf("  one sequence:   %10.0f tokens/s\n", n / one);
    printf("  %zu sequences:  %10.0f tokens/s\n", n_seq, n / many);
    return 0;
}

int main(int argc, char ** argv) {
    const std::string cmd = argc >= 2 ? argv[1] : "";
    try {
        if (cmd == "train" && argc >= 4) {
            const std::string data = argv[2];
            return cmd_build(&data, argv[3], options(argv + 4, argv + argc));
        }
        if (cmd == "init" && argc >= 3) {
            return cmd_build(nullptr, argv[2], options(argv + 3, argv + argc));
        }
        if (cmd == "bench" && argc >= 3) {
            return cmd_bench(argv[2], options(argv + 3, argv + argc));
        }
        if (argc >= 4) {
            const options opt(argv + 4, argv + argc);
            if (cmd == "generate") { return cmd_generate(argv[2], argv[3], opt); }
            if (cmd == "eval")     { return cmd_eval    (argv[2], argv[3], opt); }
            if (cmd == "learn")    { return cmd_learn   (argv[2], argv[3], opt); }
        }
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    fprintf(stderr, USAGE, argv[0], argv[0], argv[0], argv[0], argv[0], argv[0]);
    return 1;
}
