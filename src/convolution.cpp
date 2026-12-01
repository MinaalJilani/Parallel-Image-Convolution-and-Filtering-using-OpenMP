// convolution.cpp
// Implementation of the convolution library. See include/convolution.hpp for the API.

#include "convolution.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace conv {

// =====================================================================================
// The one place where work is split across threads.
//
// for_each_region(rows, cols, cfg, fn) calls fn(y, x0, x1) to process pixels
// x0..x1-1 of row y, and makes sure every (y, x) is covered exactly once.
//
//   Sequential:   plain loop over rows, no OpenMP involved.
//   RowParallel:  #pragma omp parallel for over rows. Each thread gets whole rows.
//   TileParallel: the image is cut into TxT tiles; collapse(2) turns the two tile
//                 loops into one list of tiles, which is then split across threads.
//
// schedule(runtime) means "use whatever omp_set_schedule() said", which lets one
// compiled loop be benchmarked with static, dynamic and guided scheduling.
// =====================================================================================
template <class RegionFn>
static void for_each_region(int rows, int cols, const RunConfig& cfg, RegionFn&& fn) {
    switch (cfg.mode) {
    case Mode::Sequential:
        for (int y = 0; y < rows; ++y) fn(y, 0, cols);
        break;

    case Mode::RowParallel:
        omp_set_schedule(cfg.schedule, cfg.chunk);
#pragma omp parallel for schedule(runtime) num_threads(cfg.threads)
        for (int y = 0; y < rows; ++y) fn(y, 0, cols);
        break;

    case Mode::TileParallel: {
        const int T = std::max(1, cfg.tile);
        const int tiles_y = (rows + T - 1) / T;
        const int tiles_x = (cols + T - 1) / T;
        omp_set_schedule(cfg.schedule, cfg.chunk);
#pragma omp parallel for collapse(2) schedule(runtime) num_threads(cfg.threads)
        for (int ty = 0; ty < tiles_y; ++ty) {
            for (int tx = 0; tx < tiles_x; ++tx) {
                const int y0 = ty * T, y1 = std::min(y0 + T, rows);
                const int x0 = tx * T, x1 = std::min(x0 + T, cols);
                for (int y = y0; y < y1; ++y) fn(y, x0, x1);
            }
        }
        break;
    }
    }
}

static void check_input(const cv::Mat& src) {
    CV_Assert(!src.empty());
    CV_Assert(src.depth() == CV_32F);
    CV_Assert(src.channels() == 1 || src.channels() == 3);
}

// =====================================================================================
// Kernels
// =====================================================================================
float default_sigma(int size) {
    // Same rule OpenCV uses when sigma is not given.
    return 0.3f * ((size - 1) * 0.5f - 1.0f) + 0.8f;
}

Kernel1D gaussian_kernel_1d(int size, float sigma) {
    CV_Assert(size >= 1 && size % 2 == 1);
    if (sigma <= 0.f) sigma = default_sigma(size);
    Kernel1D k;
    k.size = size;
    k.w.resize(size);
    const int r = size / 2;
    double sum = 0.0;
    for (int i = 0; i < size; ++i) {
        const double d = i - r;
        k.w[i] = static_cast<float>(std::exp(-(d * d) / (2.0 * sigma * sigma)));
        sum += k.w[i];
    }
    for (float& v : k.w) v = static_cast<float>(v / sum);
    return k;
}

Kernel2D gaussian_kernel_2d(int size, float sigma) {
    // A 2D Gaussian is the outer product of two 1D Gaussians. That is exactly why
    // the separable version gives the same answer with far fewer multiplications.
    const Kernel1D g = gaussian_kernel_1d(size, sigma);
    Kernel2D k;
    k.size = size;
    k.w.resize(size * size);
    for (int r = 0; r < size; ++r)
        for (int c = 0; c < size; ++c) k.w[r * size + c] = g.w[r] * g.w[c];
    return k;
}

Kernel2D sharpen_kernel() {
    return {3, {0, -1, 0,
                -1, 5, -1,
                0, -1, 0}};
}

Kernel2D sobel_x_kernel() {
    return {3, {-1, 0, 1,
                -2, 0, 2,
                -1, 0, 1}};
}

Kernel2D sobel_y_kernel() {
    return {3, {-1, -2, -1,
                0, 0, 0,
                1, 2, 1}};
}

// =====================================================================================
// Padding
// =====================================================================================
void pad_replicate(const cv::Mat& src, cv::Mat& padded, int r, const RunConfig& cfg) {
    check_input(src);
    const int H = src.rows, W = src.cols, C = src.channels();
    padded.create(H + 2 * r, W + 2 * r, src.type());

    for_each_region(padded.rows, padded.cols, cfg, [&](int py, int x0, int x1) {
        const int sy = std::clamp(py - r, 0, H - 1);   // nearest real row
        const float* in = src.ptr<float>(sy);
        float* out = padded.ptr<float>(py);
        for (int px = x0; px < x1; ++px) {
            const int sx = std::clamp(px - r, 0, W - 1);   // nearest real column
            for (int c = 0; c < C; ++c) out[px * C + c] = in[sx * C + c];
        }
    });
}

// =====================================================================================
// Naive 2D convolution
// =====================================================================================
void convolve2d(const cv::Mat& src, cv::Mat& dst, const Kernel2D& k, const RunConfig& cfg,
                cv::Mat& padded) {
    check_input(src);
    CV_Assert(k.size >= 1 && k.size % 2 == 1 && (int)k.w.size() == k.size * k.size);

    const int H = src.rows, W = src.cols, C = src.channels();
    const int K = k.size, r = K / 2;
    const float* kw = k.w.data();

    pad_replicate(src, padded, r, cfg);
    dst.create(H, W, src.type());
    const cv::Mat& pad = padded;

    for_each_region(H, W, cfg, [&](int y, int x0, int x1) {
        float* out = dst.ptr<float>(y);
        for (int x = x0; x < x1; ++x) {
            for (int c = 0; c < C; ++c) {
                // Output pixel (x, y) is the weighted sum of the K x K window whose
                // top-left corner is (x, y) in the padded image.
                float sum = 0.f;
                for (int ky = 0; ky < K; ++ky) {
                    const float* in = pad.ptr<float>(y + ky) + x * C + c;
                    const float* krow = kw + ky * K;
                    for (int kx = 0; kx < K; ++kx) sum += krow[kx] * in[kx * C];
                }
                out[x * C + c] = sum;
            }
        }
    });
}

void convolve2d(const cv::Mat& src, cv::Mat& dst, const Kernel2D& k, const RunConfig& cfg) {
    cv::Mat padded;
    convolve2d(src, dst, k, cfg, padded);
}

// =====================================================================================
// Separable convolution (used for the Gaussian blur optimisation)
// =====================================================================================
void convolve_separable(const cv::Mat& src, cv::Mat& dst, const Kernel1D& k, const RunConfig& cfg,
                        cv::Mat& padded, cv::Mat& tmp) {
    check_input(src);
    CV_Assert(k.size >= 1 && k.size % 2 == 1 && (int)k.w.size() == k.size);

    const int H = src.rows, W = src.cols, C = src.channels();
    const int K = k.size, r = K / 2;
    const float* kw = k.w.data();

    pad_replicate(src, padded, r, cfg);
    const cv::Mat& pad = padded;

    // Pass 1 (horizontal): blur every padded row, including the r extra rows at the
    // top and bottom, because pass 2 needs them. Result is (H + 2r) x W.
    tmp.create(H + 2 * r, W, src.type());
    for_each_region(tmp.rows, W, cfg, [&](int y, int x0, int x1) {
        const float* in = pad.ptr<float>(y);
        float* out = tmp.ptr<float>(y);
        for (int x = x0; x < x1; ++x) {
            for (int c = 0; c < C; ++c) {
                float sum = 0.f;
                const float* p = in + x * C + c;
                for (int i = 0; i < K; ++i) sum += kw[i] * p[i * C];
                out[x * C + c] = sum;
            }
        }
    });

    // Pass 2 (vertical): output row y = sum over i of kw[i] * tmp row (y + i).
    // Whole rows are added at a time, so memory is read left to right (cache friendly)
    // instead of jumping down a column one pixel at a time.
    dst.create(H, W, src.type());
    const cv::Mat& t = tmp;
    for_each_region(H, W, cfg, [&](int y, int x0, int x1) {
        float* out = dst.ptr<float>(y);
        const int a = x0 * C, b = x1 * C;
        for (int j = a; j < b; ++j) out[j] = 0.f;
        for (int i = 0; i < K; ++i) {
            const float* in = t.ptr<float>(y + i);
            const float wi = kw[i];
            for (int j = a; j < b; ++j) out[j] += wi * in[j];
        }
    });
}

void convolve_separable(const cv::Mat& src, cv::Mat& dst, const Kernel1D& k, const RunConfig& cfg) {
    cv::Mat padded, tmp;
    convolve_separable(src, dst, k, cfg, padded, tmp);
}

// =====================================================================================
// Sobel edge detection
// =====================================================================================
void edge_detect(const cv::Mat& gray, cv::Mat& dst, const RunConfig& cfg, cv::Mat& padded) {
    check_input(gray);
    CV_Assert(gray.channels() == 1);

    // Copy the 3x3 weights into local arrays. With the weights in a std::vector the
    // compiler must assume each write to the output might change them, so it reloads
    // them for every pixel, and how badly that hurts differed between the sequential
    // and OpenMP code paths. Local arrays make both paths compile to the same fast loop.
    float wx[9], wy[9];
    {
        const Kernel2D sx = sobel_x_kernel(), sy = sobel_y_kernel();
        std::copy(sx.w.begin(), sx.w.end(), wx);
        std::copy(sy.w.begin(), sy.w.end(), wy);
    }
    const int H = gray.rows, W = gray.cols;

    pad_replicate(gray, padded, 1, cfg);
    dst.create(H, W, CV_32FC1);
    const cv::Mat& pad = padded;

    for_each_region(H, W, cfg, [&](int y, int x0, int x1) {
        float* out = dst.ptr<float>(y);
        for (int x = x0; x < x1; ++x) {
            // One pass over the 3x3 window computes both gradients.
            float gx = 0.f, gy = 0.f;
            for (int ky = 0; ky < 3; ++ky) {
                const float* in = pad.ptr<float>(y + ky) + x;
                for (int kx = 0; kx < 3; ++kx) {
                    gx += wx[ky * 3 + kx] * in[kx];
                    gy += wy[ky * 3 + kx] * in[kx];
                }
            }
            out[x] = std::sqrt(gx * gx + gy * gy);
        }
    });
}

void edge_detect(const cv::Mat& gray, cv::Mat& dst, const RunConfig& cfg) {
    cv::Mat padded;
    edge_detect(gray, dst, cfg, padded);
}

// =====================================================================================
// Filters by name
// =====================================================================================
std::string filter_name(Filter f) {
    switch (f) {
    case Filter::Blur: return "blur";
    case Filter::BlurSeparable: return "blur_sep";
    case Filter::Sharpen: return "sharpen";
    case Filter::Edge: return "edge";
    }
    return "?";
}

bool parse_filter(const std::string& s, Filter& out) {
    if (s == "blur") out = Filter::Blur;
    else if (s == "blur_sep") out = Filter::BlurSeparable;
    else if (s == "sharpen") out = Filter::Sharpen;
    else if (s == "edge") out = Filter::Edge;
    else return false;
    return true;
}

std::string mode_name(Mode m) {
    switch (m) {
    case Mode::Sequential: return "sequential";
    case Mode::RowParallel: return "row";
    case Mode::TileParallel: return "tile";
    }
    return "?";
}

std::string schedule_name(omp_sched_t s) {
    switch (s) {
    case omp_sched_static: return "static";
    case omp_sched_dynamic: return "dynamic";
    case omp_sched_guided: return "guided";
    case omp_sched_auto: return "auto";
    default: return "?";
    }
}

bool parse_schedule(const std::string& s, omp_sched_t& out) {
    if (s == "static") out = omp_sched_static;
    else if (s == "dynamic") out = omp_sched_dynamic;
    else if (s == "guided") out = omp_sched_guided;
    else if (s == "auto") out = omp_sched_auto;
    else return false;
    return true;
}

int filter_kernel_size(Filter f, int blur_size) {
    return (f == Filter::Blur || f == Filter::BlurSeparable) ? blur_size : 3;
}

FilterRunner::FilterRunner(int blur_size) { set_blur_size(blur_size); }

void FilterRunner::set_blur_size(int blur_size) {
    CV_Assert(blur_size >= 1 && blur_size % 2 == 1);
    blur_size_ = blur_size;
    const float sigma = default_sigma(blur_size);
    gauss1d_ = gaussian_kernel_1d(blur_size, sigma);
    gauss2d_ = gaussian_kernel_2d(blur_size, sigma);
    sharpen_ = sharpen_kernel();
}

void FilterRunner::run(Filter f, const cv::Mat& src, cv::Mat& dst, const RunConfig& cfg) {
    switch (f) {
    case Filter::Blur: convolve2d(src, dst, gauss2d_, cfg, padded_); break;
    case Filter::BlurSeparable: convolve_separable(src, dst, gauss1d_, cfg, padded_, tmp_); break;
    case Filter::Sharpen: convolve2d(src, dst, sharpen_, cfg, padded_); break;
    case Filter::Edge: edge_detect(src, dst, cfg, padded_); break;
    }
}

// =====================================================================================
// Helpers
// =====================================================================================
cv::Mat to_float(const cv::Mat& img8u) {
    cv::Mat f;
    img8u.convertTo(f, CV_32F);
    return f;
}

cv::Mat to_8u(const cv::Mat& imgf) {
    cv::Mat u;
    imgf.convertTo(u, CV_8U);   // convertTo clamps (saturates) to 0..255
    return u;
}

cv::Mat to_gray_float(const cv::Mat& imgf) {
    if (imgf.channels() == 1) return imgf.clone();
    cv::Mat g;
    cv::cvtColor(imgf, g, cv::COLOR_BGR2GRAY);
    return g;
}

cv::Mat make_synthetic_image(int width, int height, int channels, unsigned seed) {
    CV_Assert(channels == 1 || channels == 3);
    cv::Mat img(height, width, CV_8UC3);

    // Smooth background gradient.
    for (int y = 0; y < height; ++y) {
        cv::Vec3b* row = img.ptr<cv::Vec3b>(y);
        for (int x = 0; x < width; ++x) {
            row[x] = cv::Vec3b(static_cast<uchar>(255.0 * x / width),
                               static_cast<uchar>(255.0 * y / height),
                               static_cast<uchar>(128 + 100 * std::sin(x * 0.01) * std::cos(y * 0.01)));
        }
    }

    // Sharp shapes and text, scaled to the image size.
    cv::RNG rng(seed);
    const int s = std::max(1, std::min(width, height) / 40);
    const int shapes = std::max(10, (width / 200) * (height / 200));
    for (int i = 0; i < shapes; ++i) {
        const cv::Point p(rng.uniform(0, width), rng.uniform(0, height));
        const cv::Scalar col(rng.uniform(0, 256), rng.uniform(0, 256), rng.uniform(0, 256));
        switch (i % 3) {
        case 0: cv::circle(img, p, rng.uniform(s, 4 * s), col, cv::FILLED, cv::LINE_8); break;
        case 1: cv::rectangle(img, p, p + cv::Point(rng.uniform(s, 6 * s), rng.uniform(s, 6 * s)), col,
                              cv::FILLED); break;
        case 2: cv::line(img, p, cv::Point(rng.uniform(0, width), rng.uniform(0, height)), col,
                         std::max(1, s / 4)); break;
        }
    }
    cv::putText(img, "PDC OpenMP", cv::Point(width / 20, height / 2), cv::FONT_HERSHEY_SIMPLEX,
                std::max(1.0, width / 400.0), cv::Scalar(255, 255, 255), std::max(2, s / 2));

    // Mild noise so blur has something to smooth out.
    cv::Mat noise(img.size(), CV_16SC3);
    cv::randn(noise, 0, 8);
    cv::Mat img16;
    img.convertTo(img16, CV_16SC3);
    img16 += noise;
    img16.convertTo(img, CV_8UC3);

    if (channels == 1) {
        cv::Mat g;
        cv::cvtColor(img, g, cv::COLOR_BGR2GRAY);
        return g;
    }
    return img;
}

}  // namespace conv
