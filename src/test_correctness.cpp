// test_correctness.cpp
// Checks that every filter gives the right answer before anything is timed.
//
//   1. Every parallel configuration (row/tile, 1-8 threads, static/dynamic/guided,
//      several chunk and tile sizes) must match the sequential output exactly.
//   2. The sequential output must match OpenCV's own implementation
//      (filter2D / sepFilter2D / Sobel) to within a small floating-point tolerance.
//   3. The separable blur must match the naive 2D blur.
//
// Usage:
//   test_correctness [image_path] [--out DIR] [--size WxH] [--blur-size N]
// Without an image path, a synthetic test picture is generated.
// Before/after images are written to DIR (default: test_output) for a visual check.

#include "convolution.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

using namespace conv;

static double max_abs_diff(const cv::Mat& a, const cv::Mat& b) {
    CV_Assert(a.size() == b.size() && a.type() == b.type());
    return cv::norm(a, b, cv::NORM_INF);
}

// What OpenCV produces for the same filter, used as an independent reference.
static cv::Mat opencv_reference(Filter f, const cv::Mat& in, int blur_size) {
    cv::Mat out;
    const float sigma = default_sigma(blur_size);
    switch (f) {
    case Filter::Blur: {
        const Kernel2D k = gaussian_kernel_2d(blur_size, sigma);
        cv::Mat km(k.size, k.size, CV_32F, const_cast<float*>(k.w.data()));
        cv::filter2D(in, out, CV_32F, km, cv::Point(-1, -1), 0, cv::BORDER_REPLICATE);
        break;
    }
    case Filter::BlurSeparable: {
        const Kernel1D k = gaussian_kernel_1d(blur_size, sigma);
        cv::Mat km(1, k.size, CV_32F, const_cast<float*>(k.w.data()));
        cv::sepFilter2D(in, out, CV_32F, km, km, cv::Point(-1, -1), 0, cv::BORDER_REPLICATE);
        break;
    }
    case Filter::Sharpen: {
        const Kernel2D k = sharpen_kernel();
        cv::Mat km(3, 3, CV_32F, const_cast<float*>(k.w.data()));
        cv::filter2D(in, out, CV_32F, km, cv::Point(-1, -1), 0, cv::BORDER_REPLICATE);
        break;
    }
    case Filter::Edge: {
        cv::Mat gx, gy;
        cv::Sobel(in, gx, CV_32F, 1, 0, 3, 1, 0, cv::BORDER_REPLICATE);
        cv::Sobel(in, gy, CV_32F, 0, 1, 3, 1, 0, cv::BORDER_REPLICATE);
        cv::magnitude(gx, gy, out);
        break;
    }
    }
    return out;
}

struct Counts {
    int checks = 0, failures = 0;
};

// Runs all checks for one input image. Returns the sequential outputs (for saving).
static std::vector<cv::Mat> check_image(const std::string& label, const cv::Mat& color,
                                        int blur_size, Counts& counts) {
    const cv::Mat gray = to_gray_float(color);
    const Filter filters[] = {Filter::Blur, Filter::BlurSeparable, Filter::Sharpen, Filter::Edge};
    const omp_sched_t schedules[] = {omp_sched_static, omp_sched_dynamic, omp_sched_guided};
    const int thread_counts[] = {1, 2, 3, 4, 8};
    const int chunks[] = {0, 1, 7};
    const int tiles[] = {8, 37, 64};
    const double opencv_tol = 0.05;   // pixel values are 0..255

    FilterRunner runner(blur_size);
    std::vector<cv::Mat> outputs;

    std::printf("\n== %s (%dx%d, blur size %d) ==\n", label.c_str(), color.cols, color.rows, blur_size);
    std::printf("%-9s %-30s %-34s %s\n", "filter", "parallel vs sequential", "sequential vs OpenCV", "result");

    for (Filter f : filters) {
        const cv::Mat& in = (f == Filter::Edge) ? gray : color;

        RunConfig seq;   // defaults to Sequential
        cv::Mat ref;
        runner.run(f, in, ref, seq);
        outputs.push_back(ref.clone());

        // 1. every parallel configuration vs sequential
        int configs = 0;
        double worst = 0.0;
        cv::Mat out;
        for (Mode m : {Mode::RowParallel, Mode::TileParallel}) {
            for (int t : thread_counts) {
                for (omp_sched_t s : schedules) {
                    for (int ch : chunks) {
                        for (int tile : tiles) {
                            if (m == Mode::RowParallel && tile != tiles[0]) continue;   // tile unused
                            RunConfig cfg{m, t, s, ch, tile};
                            out.release();
                            runner.run(f, in, out, cfg);
                            worst = std::max(worst, max_abs_diff(out, ref));
                            ++configs;
                        }
                    }
                }
            }
        }

        // 2. sequential vs OpenCV
        const double cv_diff = max_abs_diff(ref, opencv_reference(f, in, blur_size));

        const bool ok = (worst == 0.0) && (cv_diff <= opencv_tol);
        counts.checks += 2;
        counts.failures += (worst == 0.0 ? 0 : 1) + (cv_diff <= opencv_tol ? 0 : 1);

        char a[64], b[64];
        std::snprintf(a, sizeof a, "%d configs, max diff %.3g", configs, worst);
        std::snprintf(b, sizeof b, "max diff %.3g (tol %.2g)", cv_diff, opencv_tol);
        std::printf("%-9s %-30s %-34s %s\n", filter_name(f).c_str(), a, b, ok ? "PASS" : "FAIL");
    }

    // 3. separable blur vs naive 2D blur (outputs[0] and outputs[1])
    const double sep_diff = max_abs_diff(outputs[0], outputs[1]);
    const bool sep_ok = sep_diff <= 0.01;
    counts.checks += 1;
    counts.failures += sep_ok ? 0 : 1;
    std::printf("separable vs naive blur: max diff %.3g  %s\n", sep_diff, sep_ok ? "PASS" : "FAIL");

    return outputs;
}

int main(int argc, char** argv) {
    std::string image_path, out_dir = "test_output";
    int width = 1024, height = 768, blur_size = 15;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--size" && i + 1 < argc) std::sscanf(argv[++i], "%dx%d", &width, &height);
        else if (a == "--blur-size" && i + 1 < argc) blur_size = std::stoi(argv[++i]);
        else if (!a.empty() && a[0] != '-') image_path = a;
        else { std::fprintf(stderr, "unknown argument: %s\n", a.c_str()); return 2; }
    }

    cv::Mat img8;
    if (!image_path.empty()) {
        img8 = cv::imread(image_path, cv::IMREAD_COLOR);
        if (img8.empty()) { std::fprintf(stderr, "could not read %s\n", image_path.c_str()); return 2; }
    } else {
        img8 = make_synthetic_image(width, height, 3);
    }

    std::printf("OpenMP max threads on this machine: %d\n", omp_get_max_threads());
    Counts counts;

    const cv::Mat color = to_float(img8);
    std::vector<cv::Mat> outs = check_image(image_path.empty() ? "synthetic image" : image_path,
                                            color, blur_size, counts);

    // Edge cases: an odd-sized tiny image, and a kernel almost as big as the image,
    // so most pixels touch the replicated border.
    cv::Mat tiny(23, 37, CV_32FC3);
    cv::randu(tiny, 0, 255);
    check_image("tiny odd-sized image", tiny, 3, counts);
    check_image("tiny image, huge kernel", tiny, 31, counts);

    // Save before/after images for a visual check.
    std::filesystem::create_directories(out_dir);
    const char* names[] = {"blur", "blur_sep", "sharpen", "edge"};
    cv::imwrite(out_dir + "/input.png", img8);
    for (int i = 0; i < 4; ++i) cv::imwrite(out_dir + "/" + names[i] + ".png", to_8u(outs[i]));

    // One side-by-side strip: input | blur | sharpen | edge (scaled down for viewing).
    std::vector<cv::Mat> strip;
    cv::Mat edge3;
    cv::cvtColor(to_8u(outs[3]), edge3, cv::COLOR_GRAY2BGR);
    for (const cv::Mat& m : {img8, to_8u(outs[0]), to_8u(outs[2]), edge3}) {
        cv::Mat small;
        const double scale = 480.0 / m.cols;
        cv::resize(m, small, cv::Size(), scale, scale, cv::INTER_AREA);
        strip.push_back(small);
    }
    cv::Mat side_by_side;
    cv::hconcat(strip, side_by_side);
    cv::imwrite(out_dir + "/side_by_side.png", side_by_side);
    std::printf("\nImages written to %s/\n", out_dir.c_str());

    std::printf("\n%d checks, %d failed -> %s\n", counts.checks, counts.failures,
                counts.failures == 0 ? "ALL PASSED" : "FAILURES");
    return counts.failures == 0 ? 0 : 1;
}
