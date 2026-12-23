// Train, run and evaluate an Echo State Network language model with nothing
// but the C++11 standard library. See esn-scratch.h and README.md.

#include "esn-scratch.h"

using namespace esn_scratch;

static const char USAGE[] =
    "usage:\n"
    "  %s train    <text> <model.gguf> [options]\n"
    "  %s generate <model.gguf> <prompt> [-n bytes] [--temp t] [--seed s]\n"
    "  %s eval     <model.gguf> <text>\n"
    "\n"
    "train options (default):\n"
    "  --reservoir-size n    (1024)    neurons\n"
    "  --embedding-dim n     (512)     size of the random token embeddings\n"
    "  --spectral-radius r   (0.95)    in (0, 1)\n"
    "  --connectivity c      (0.1)     fraction of nonzero reservoir weights\n"
    "  --leaking-rate a      (0.3)     in (0, 1]\n"
    "  --input-scaling s     (1)\n"
    "  --feedback-scaling s  (0)       feed the emitted token back; 0 = off\n"
    "  --activation f        (tanh)    tanh, sigmoid or leaky_relu\n"
    "  --use-bias            (off)     random reservoir bias\n"
    "  --seq-length n        (512)     bytes per training sequence\n"
    "  --val-fraction f      (0.1)     of the sequences, held out to pick lambda\n"
    "  --lambdas a,b,...     (0.001,0.01,0.1,1,10,100,1000)  ridge penalties to try\n"
    "  --online              (off)     let llama_esn_update_readout adapt the model\n"
    "  --seed s              (42)\n"
    "  --threads n           (all)     does not change the result\n";

static double to_double(const std::string & s) {
    size_t used = 0;
    double v    = 0.0;
    try {
        v = std::stod(s, &used);
    } catch (const std::exception &) {
        used = 0;
    }
    if (used == 0 || used != s.size() || !std::isfinite(v)) {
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

// options after the positional arguments
struct options {
    std::vector<std::string> args;
    size_t                   i;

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

static int cmd_train(const std::string & text_path, const std::string & out_path, options opt) {
    model        m;
    train_params p;
    uint32_t     seed   = 42;
    bool         online = false;
    p.n_threads = (int) std::max(1u, std::thread::hardware_concurrency());

    std::string o;
    while (opt.next(o)) {
        if      (o == "--reservoir-size")   { m.cfg.n_res            = to_count(opt.value()); }
        else if (o == "--embedding-dim")    { m.cfg.n_embd           = to_count(opt.value()); }
        else if (o == "--spectral-radius")  { m.cfg.spectral_radius  = (float) to_double(opt.value()); }
        else if (o == "--connectivity")     { m.cfg.connectivity     = (float) to_double(opt.value()); }
        else if (o == "--leaking-rate")     { m.cfg.leaking_rate     = (float) to_double(opt.value()); }
        else if (o == "--input-scaling")    { m.cfg.input_scaling    = (float) to_double(opt.value()); }
        else if (o == "--feedback-scaling") { m.cfg.feedback_scaling = (float) to_double(opt.value()); }
        else if (o == "--activation") {
            const std::string a = opt.value();
            if      (a == "tanh")       { m.cfg.act = TANH; }
            else if (a == "sigmoid")    { m.cfg.act = SIGMOID; }
            else if (a == "leaky_relu") { m.cfg.act = LEAKY_RELU; }
            else { throw std::invalid_argument("unknown activation '" + a + "'"); }
        }
        else if (o == "--use-bias")     { m.cfg.use_bias = true; }
        else if (o == "--seq-length")   { p.seq_len      = to_count(opt.value()); }
        else if (o == "--val-fraction") { p.val_fraction = to_double(opt.value()); }
        else if (o == "--lambdas") {
            p.lambdas.clear();
            const std::string list = opt.value();
            for (size_t b = 0; b <= list.size();) {
                const size_t e = std::min(list.find(',', b), list.size());
                p.lambdas.push_back(to_double(list.substr(b, e - b)));
                b = e + 1;
            }
        }
        else if (o == "--online")  { online = true; }
        else if (o == "--seed")    { seed = to_count(opt.value()); }
        else if (o == "--threads") { p.n_threads = (int) std::min(1024u, std::max(1u, to_count(opt.value()))); }
        else { throw std::invalid_argument("unknown option " + o); }
    }

    const std::vector<uint8_t> text = read_file(text_path);
    const double radius = m.init(seed, p.n_threads);
    fprintf(stderr, "reservoir: %u neurons, %zu connections, spectral radius %.4f -> %.4g\n",
            m.cfg.n_res, m.w_res.val.size(), radius, m.cfg.spectral_radius);
    const train_result r = train(m, text, p);
    save_gguf(m, out_path, online);
    printf("lambda %g: %.4f bits/byte, accuracy %.4f on held-out text (uniform: 8 bits)\n",
            r.lambda, r.val_bits, r.val_acc);
    printf("wrote %s\n", out_path.c_str());
    return 0;
}

static int cmd_generate(const std::string & model_path, const std::string & prompt, options opt) {
    uint32_t n = 200, seed = 42;
    double   temp = 0.8;
    std::string o;
    while (opt.next(o)) {
        if      (o == "-n")     { n    = to_count(opt.value()); }
        else if (o == "--temp") { temp = to_double(opt.value()); }
        else if (o == "--seed") { seed = to_count(opt.value()); }
        else { throw std::invalid_argument("unknown option " + o); }
    }
    if (prompt.empty() || temp < 0.0) {
        throw std::invalid_argument("need a non-empty prompt and --temp >= 0");
    }
    const model m = load_gguf(model_path);
    session     s(m);
    rng         gen(seed);
    for (char c : prompt) {
        s.feed((uint8_t) c);
    }
    fwrite(prompt.data(), 1, prompt.size(), stdout);
    for (uint32_t i = 0; i < n; ++i) {
        const auto & z    = s.logits;
        size_t       pick = (size_t) (std::max_element(z.begin(), z.end()) - z.begin());
        if (temp > 0.0) {
            const double top = z[pick];
            double w[N_VOCAB], sum = 0.0;
            for (int k = 0; k < N_VOCAB; ++k) {
                w[k] = std::exp((z[k] - top) / temp);
                sum += w[k];
            }
            double u = gen.uniform() * sum;
            for (int k = 0; k < N_VOCAB; ++k) {
                u -= w[k];
                if (u < 0.0) {
                    pick = (size_t) k;
                    break;
                }
            }
        }
        fputc((int) pick, stdout);
        fflush(stdout);
        s.feed((uint8_t) pick);
    }
    fputc('\n', stdout);
    return 0;
}

static int cmd_eval(const std::string & model_path, const std::string & text_path, options opt) {
    std::string o;
    if (opt.next(o)) {
        throw std::invalid_argument("unknown option " + o);
    }
    const eval_result r = evaluate(load_gguf(model_path), read_file(text_path));
    printf("%zu bytes: %.4f bits/byte, accuracy %.4f (uniform: 8 bits)\n", r.n, r.bits, r.accuracy);
    return 0;
}

int main(int argc, char ** argv) {
    const std::string cmd = argc >= 4 ? argv[1] : "";
    try {
        if (cmd == "train" || cmd == "generate" || cmd == "eval") {
            const options opt = { std::vector<std::string>(argv + 4, argv + argc), 0 };
            return cmd == "train"    ? cmd_train   (argv[2], argv[3], opt)
                 : cmd == "generate" ? cmd_generate(argv[2], argv[3], opt)
                                     : cmd_eval    (argv[2], argv[3], opt);
        }
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    fprintf(stderr, USAGE, argv[0], argv[0], argv[0]);
    return 1;
}
