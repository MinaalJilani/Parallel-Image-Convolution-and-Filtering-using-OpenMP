// benchmark.cpp
// Benchmark harness: times every filter across thread counts, OpenMP schedules,
// chunk sizes and tile sizes, and writes one CSV row per measurement.
//
// Four experiments (pick with --experiments, default: all):
//   threads    sequential baseline, then row-parallel with static scheduling at each
//              thread count -> speedup and efficiency curves
//   schedule   row-parallel at each thread count with static / dynamic / guided and
//              each chunk size
//   tile       tile-parallel at each thread count with each tile size
//   separable  naive 2D Gaussian vs separable Gaussian, for several kernel sizes
//
// Workload (pick one):
//   --size WxH          one synthetic image (default 4000x3000)
//   --image PATH        one image from disk
//   --dir PATH          a batch of images from a folder (use --limit to cap how many)
//   --gray              work on 1-channel images (needed for very large images)
//
// Timing: each configuration runs once as a warm-up, then --reps more times.
// The CSV reports the median and the minimum. Image loading and conversion are
// never inside the timed region.
//
// Example:
//   benchmark --size 4000x3000 --threads 1,2,4,8,16 --reps 5 --out results.csv

#include "convolution.hpp"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace conv;
namespace fs = std::filesystem;

// ------------------------------------------------------------------ options

struct Options {
    std::string image, dir, out = "results.csv";
    int width = 4000, height = 3000, limit = 50;
    bool gray = false;
    std::vector<std::string> experiments = {"threads", "schedule", "tile", "separable"};
    std::vector<Filter> filters = {Filter::Blur, Filter::Sharpen, Filter::Edge};
    std::vector<int> threads = {1, 2, 4, 8, 16};
    std::vector<omp_sched_t> schedules = {omp_sched_static, omp_sched_dynamic, omp_sched_guided};
    std::vector<int> chunks = {0, 1, 64};
    std::vector<int> tiles = {16, 32, 64, 128, 256};
    int blur_size = 15;
    std::vector<int> blur_sizes = {7, 15, 31};
    int reps = 3;
};

static std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> parts;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) if (!item.empty()) parts.push_back(item);
    return parts;
}

static std::vector<int> split_ints(const std::string& s) {
    std::vector<int> v;
    for (const auto& p : split(s)) v.push_back(std::stoi(p));
    return v;
}

static void usage() {
    std::puts(
        "benchmark [options]\n"
        "  workload:   --size WxH | --image PATH | --dir PATH [--limit N]   [--gray]\n"
        "  sweep:      --experiments threads,schedule,tile,separable\n"
        "              --filters blur,blur_sep,sharpen,edge\n"
        "              --threads 1,2,4,8,16   --schedules static,dynamic,guided\n"
        "              --chunks 0,1,64 (0 = OpenMP default)   --tiles 16,32,64,128,256\n"
        "              --blur-size 15   --blur-sizes 7,15,31 (separable experiment)\n"
        "  timing:     --reps 3\n"
        "  output:     --out results.csv");
}

static bool parse_args(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value after " + a);
            return argv[++i];
        };
        if (a == "--size") {
            if (std::sscanf(next().c_str(), "%dx%d", &o.width, &o.height) != 2) return false;
        } else if (a == "--image") o.image = next();
        else if (a == "--dir") o.dir = next();
        else if (a == "--limit") o.limit = std::stoi(next());
        else if (a == "--gray") o.gray = true;
        else if (a == "--experiments") o.experiments = split(next());
        else if (a == "--filters") {
            o.filters.clear();
            for (const auto& s : split(next())) {
                Filter f;
                if (!parse_filter(s, f)) { std::fprintf(stderr, "unknown filter %s\n", s.c_str()); return false; }
                o.filters.push_back(f);
            }
        } else if (a == "--threads") o.threads = split_ints(next());
        else if (a == "--schedules") {
            o.schedules.clear();
            for (const auto& s : split(next())) {
                omp_sched_t sc;
                if (!parse_schedule(s, sc)) { std::fprintf(stderr, "unknown schedule %s\n", s.c_str()); return false; }
                o.schedules.push_back(sc);
            }
        } else if (a == "--chunks") o.chunks = split_ints(next());
        else if (a == "--tiles") o.tiles = split_ints(next());
        else if (a == "--blur-size") o.blur_size = std::stoi(next());
        else if (a == "--blur-sizes") o.blur_sizes = split_ints(next());
        else if (a == "--reps") o.reps = std::max(1, std::stoi(next()));
        else if (a == "--out") o.out = next();
        else if (a == "--help" || a == "-h") { usage(); std::exit(0); }
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return false; }
    }
    return true;
}

// ------------------------------------------------------------------ workload

struct Workload {
    std::vector<cv::Mat> color;   // input for blur / sharpen (1 or 3 channels)
    std::vector<cv::Mat> gray;    // input for edge detection (always 1 channel)
    std::vector<cv::Mat> out;     // output buffers, reused across runs
    int width = 0, height = 0, channels = 0;
    std::string description;
};

static void add_image(Workload& wl, const cv::Mat& img8, bool gray_only) {
    cv::Mat f = to_float(img8);
    cv::Mat g = to_gray_float(f);
    wl.color.push_back(gray_only ? g : f);
    wl.gray.push_back(g);
}

static bool load_workload(const Options& o, Workload& wl) {
    const int load_flag = o.gray ? cv::IMREAD_GRAYSCALE : cv::IMREAD_COLOR;
    if (!o.dir.empty()) {
        std::vector<fs::path> files;
        for (const auto& e : fs::directory_iterator(o.dir)) {
            std::string ext = e.path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp" || ext == ".tif" || ext == ".tiff")
                files.push_back(e.path());
        }
        std::sort(files.begin(), files.end());
        if ((int)files.size() > o.limit) files.resize(o.limit);
        for (const auto& p : files) {
            cv::Mat img = cv::imread(p.string(), load_flag);
            if (img.empty()) { std::fprintf(stderr, "skipping unreadable %s\n", p.string().c_str()); continue; }
            add_image(wl, img, o.gray);
        }
        if (wl.color.empty()) { std::fprintf(stderr, "no images found in %s\n", o.dir.c_str()); return false; }
        wl.description = "batch of " + std::to_string(wl.color.size()) + " images from " + o.dir;
    } else if (!o.image.empty()) {
        cv::Mat img = cv::imread(o.image, load_flag);
        if (img.empty()) { std::fprintf(stderr, "could not read %s\n", o.image.c_str()); return false; }
        add_image(wl, img, o.gray);
        wl.description = o.image;
    } else {
        add_image(wl, make_synthetic_image(o.width, o.height, o.gray ? 1 : 3), o.gray);
        wl.description = "synthetic image";
    }
    wl.width = wl.color[0].cols;
    wl.height = wl.color[0].rows;
    wl.channels = wl.color[0].channels();
    wl.out.resize(wl.color.size());
    return true;
}

// ------------------------------------------------------------------ timing

struct Timing {
    double median_ms = 0, min_ms = 0;
};

static Timing measure(FilterRunner& runner, Filter f, Workload& wl, const RunConfig& cfg, int reps) {
    const std::vector<cv::Mat>& inputs = (f == Filter::Edge) ? wl.gray : wl.color;
    auto run_once = [&] {
        for (size_t i = 0; i < inputs.size(); ++i) runner.run(f, inputs[i], wl.out[i], cfg);
    };

    run_once();   // warm-up: allocates buffers, faults in memory, wakes the thread pool

    std::vector<double> times;
    for (int r = 0; r < reps; ++r) {
        const double t0 = omp_get_wtime();
        run_once();
        times.push_back((omp_get_wtime() - t0) * 1000.0);
    }
    std::sort(times.begin(), times.end());
    return {times[times.size() / 2], times.front()};
}

// ------------------------------------------------------------------ CSV

class CsvWriter {
public:
    CsvWriter(const std::string& path, const Workload& wl, int reps) : f_(path), wl_(wl), reps_(reps) {
        f_ << "experiment,filter,mode,width,height,channels,images,kernel_size,threads,schedule,chunk,tile,"
              "reps,median_ms,min_ms,seq_ms,speedup,efficiency,speedup_vs_naive_seq\n";
    }
    bool ok() const { return f_.good(); }

    // naive_seq_ms > 0 adds the speedup against the sequential naive 2D blur.
    void row(const std::string& exp, Filter f, int kernel, const RunConfig& cfg, const Timing& t,
             double seq_ms, double naive_seq_ms = 0) {
        const bool seq = cfg.mode == Mode::Sequential;
        const int threads = seq ? 1 : cfg.threads;
        const double speedup = seq_ms / t.median_ms;
        f_ << exp << ',' << filter_name(f) << ',' << mode_name(cfg.mode) << ',' << wl_.width << ','
           << wl_.height << ',' << wl_.channels << ',' << wl_.color.size() << ',' << kernel << ',' << threads
           << ',' << (seq ? "" : schedule_name(cfg.schedule)) << ',' << (seq ? 0 : cfg.chunk) << ','
           << (cfg.mode == Mode::TileParallel ? cfg.tile : 0) << ',' << reps_ << ',' << t.median_ms << ','
           << t.min_ms << ',' << seq_ms << ',' << speedup << ',' << speedup / threads << ',';
        if (naive_seq_ms > 0) f_ << naive_seq_ms / t.median_ms;
        f_ << '\n';
        f_.flush();   // keep partial results if the run is stopped early
    }

private:
    std::ofstream f_;
    const Workload& wl_;
    int reps_;
};

// ------------------------------------------------------------------ main

int main(int argc, char** argv) {
    Options o;
    try {
        if (!parse_args(argc, argv, o)) { usage(); return 2; }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 2;
    }

    Workload wl;
    if (!load_workload(o, wl)) return 2;

    const int procs = omp_get_num_procs();
    const double mb = (double)wl.width * wl.height * wl.channels * 4 * wl.color.size() / (1024.0 * 1024.0);
    std::printf("Workload: %s, %dx%d, %d channel(s), %.0f MB as float\n", wl.description.c_str(), wl.width,
                wl.height, wl.channels, mb);
    std::printf("Logical processors visible to OpenMP: %d\n", procs);
    for (int t : o.threads)
        if (t > procs)
            std::printf("Note: %d threads is more than the %d logical processors here, so expect "
                        "speedup to flatten or drop at that count.\n", t, procs);

    const fs::path out_dir = fs::path(o.out).parent_path();
    if (!out_dir.empty()) fs::create_directories(out_dir);
    CsvWriter csv(o.out, wl, o.reps);
    if (!csv.ok()) { std::fprintf(stderr, "could not open %s\n", o.out.c_str()); return 2; }

    // Machine and run details, so the numbers can be interpreted later.
    {
        fs::path meta = fs::path(o.out).replace_extension("").string() + "_meta.txt";
        std::ofstream m(meta);
        const std::time_t now = std::time(nullptr);
        m << "date: " << std::ctime(&now);
        m << "logical_processors: " << procs << "\n";
        m << "openmp_version: " << _OPENMP << "\n";
        m << "opencv_version: " << CV_VERSION << "\n";
#ifdef __VERSION__
        m << "compiler: " << __VERSION__ << "\n";
#endif
        m << "workload: " << wl.description << " " << wl.width << "x" << wl.height << "x" << wl.channels << "\n";
        m << "command:";
        for (int i = 0; i < argc; ++i) m << ' ' << argv[i];
        m << "\n";
    }

    FilterRunner runner(o.blur_size);
    std::map<std::pair<int, int>, double> seq_cache;   // (filter, kernel size) -> sequential median ms

    auto log = [](const std::string& exp, Filter f, int kernel, const RunConfig& cfg, const Timing& t,
                  double seq_ms) {
        std::printf("[%-9s] %-8s k=%-2d %-10s", exp.c_str(), filter_name(f).c_str(), kernel,
                    mode_name(cfg.mode).c_str());
        if (cfg.mode != Mode::Sequential) {
            std::printf(" t=%-2d %-7s chunk=%-3d", cfg.threads, schedule_name(cfg.schedule).c_str(), cfg.chunk);
            if (cfg.mode == Mode::TileParallel) std::printf(" tile=%-3d", cfg.tile);
        }
        std::printf("  %9.2f ms", t.median_ms);
        if (cfg.mode != Mode::Sequential) std::printf("  speedup %5.2fx", seq_ms / t.median_ms);
        std::printf("\n");
        std::fflush(stdout);
    };

    // Sequential baseline for a filter at the runner's current blur size.
    // Measured once and reused by every experiment.
    auto baseline = [&](const std::string& exp, Filter f) -> double {
        const int k = filter_kernel_size(f, runner.blur_size());
        const auto key = std::make_pair(static_cast<int>(f), k);
        RunConfig seq;
        auto it = seq_cache.find(key);
        if (it == seq_cache.end()) {
            const Timing t = measure(runner, f, wl, seq, o.reps);
            it = seq_cache.emplace(key, t.median_ms).first;
            log(exp, f, k, seq, t, t.median_ms);
            csv.row(exp, f, k, seq, t, t.median_ms);
        }
        return it->second;
    };

    auto has = [&](const std::string& e) {
        return std::find(o.experiments.begin(), o.experiments.end(), e) != o.experiments.end();
    };

    const auto start = std::chrono::steady_clock::now();

    // ---- Experiment 1: speedup and efficiency vs thread count
    if (has("threads")) {
        runner.set_blur_size(o.blur_size);
        for (Filter f : o.filters) {
            const int k = filter_kernel_size(f, o.blur_size);
            const double seq = baseline("threads", f);
            for (int t : o.threads) {
                RunConfig cfg{Mode::RowParallel, t, omp_sched_static, 0, 0};
                const Timing tm = measure(runner, f, wl, cfg, o.reps);
                log("threads", f, k, cfg, tm, seq);
                csv.row("threads", f, k, cfg, tm, seq);
            }
        }
    }

    // ---- Experiment 2: scheduling policy and chunk size
    if (has("schedule")) {
        runner.set_blur_size(o.blur_size);
        for (Filter f : o.filters) {
            const int k = filter_kernel_size(f, o.blur_size);
            const double seq = baseline("schedule", f);
            for (int t : o.threads)
                for (omp_sched_t s : o.schedules)
                    for (int ch : o.chunks) {
                        RunConfig cfg{Mode::RowParallel, t, s, ch, 0};
                        const Timing tm = measure(runner, f, wl, cfg, o.reps);
                        log("schedule", f, k, cfg, tm, seq);
                        csv.row("schedule", f, k, cfg, tm, seq);
                    }
        }
    }

    // ---- Experiment 3: tile size
    if (has("tile")) {
        runner.set_blur_size(o.blur_size);
        for (Filter f : o.filters) {
            const int k = filter_kernel_size(f, o.blur_size);
            const double seq = baseline("tile", f);
            for (int t : o.threads)
                for (int tile : o.tiles) {
                    RunConfig cfg{Mode::TileParallel, t, omp_sched_static, 0, tile};
                    const Timing tm = measure(runner, f, wl, cfg, o.reps);
                    log("tile", f, k, cfg, tm, seq);
                    csv.row("tile", f, k, cfg, tm, seq);
                }
        }
    }

    // ---- Experiment 4: separable vs naive Gaussian blur
    if (has("separable")) {
        for (int k : o.blur_sizes) {
            runner.set_blur_size(k);
            const double naive_seq = baseline("separable", Filter::Blur);
            const double sep_seq = baseline("separable", Filter::BlurSeparable);
            std::printf("[separable] k=%d sequential: separable is %.2fx faster than naive\n", k,
                        naive_seq / sep_seq);
            for (int t : o.threads) {
                for (Filter f : {Filter::Blur, Filter::BlurSeparable}) {
                    const double seq = (f == Filter::Blur) ? naive_seq : sep_seq;
                    RunConfig cfg{Mode::RowParallel, t, omp_sched_static, 0, 0};
                    const Timing tm = measure(runner, f, wl, cfg, o.reps);
                    log("separable", f, k, cfg, tm, seq);
                    csv.row("separable", f, k, cfg, tm, seq, naive_seq);
                }
            }
        }
    }

    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("\nDone in %.1f s. Results written to %s\n", secs, o.out.c_str());
    return 0;
}
