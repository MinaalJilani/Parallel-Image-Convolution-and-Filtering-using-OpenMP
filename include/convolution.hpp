// convolution.hpp
// Core image convolution library for the PDC project:
// "Parallel Image Convolution and Filtering using OpenMP".
//
// Images are cv::Mat with float pixels (CV_32FC1 for grayscale, CV_32FC3 for colour).
// Every filter can run in three modes:
//   Sequential   - plain nested loops, no OpenMP at all (the baseline)
//   RowParallel  - image rows are split across threads
//   TileParallel - the image is cut into square tiles and the tiles are split across threads
//
// All three modes do exactly the same arithmetic for every pixel, so their outputs
// are bit-for-bit identical. Only the order in which pixels are visited changes.

#pragma once

#include <opencv2/core.hpp>
#include <omp.h>

#include <string>
#include <vector>

namespace conv {

// ---------------------------------------------------------------- kernels

// A square 2D kernel stored row by row. size is odd (3, 5, 7, ...).
struct Kernel2D {
    int size = 0;
    std::vector<float> w;
};

// A 1D kernel used by the separable blur (one row pass + one column pass).
struct Kernel1D {
    int size = 0;
    std::vector<float> w;
};

Kernel1D gaussian_kernel_1d(int size, float sigma);   // normalised to sum to 1
Kernel2D gaussian_kernel_2d(int size, float sigma);   // outer product of the 1D kernel
Kernel2D sharpen_kernel();                            // 3x3 [0 -1 0; -1 5 -1; 0 -1 0]
Kernel2D sobel_x_kernel();                            // 3x3 horizontal gradient
Kernel2D sobel_y_kernel();                            // 3x3 vertical gradient

// A sensible default sigma for a given Gaussian kernel size (the kernel covers +/- 3 sigma).
float default_sigma(int size);

// ---------------------------------------------------------------- how to run

enum class Mode { Sequential, RowParallel, TileParallel };

struct RunConfig {
    Mode mode = Mode::Sequential;
    int threads = 1;                          // ignored in Sequential mode
    omp_sched_t schedule = omp_sched_static;  // static, dynamic or guided
    int chunk = 0;                            // 0 = let OpenMP pick its default chunk size
    int tile = 64;                            // tile edge in pixels (TileParallel only)
};

// ---------------------------------------------------------------- operations

// Copy src into a bigger image with r extra pixels on every side.
// The extra pixels repeat the nearest edge pixel ("replicate" border),
// so the convolution loop never has to check image bounds.
void pad_replicate(const cv::Mat& src, cv::Mat& padded, int r, const RunConfig& cfg);

// Naive 2D convolution: every output pixel reads size x size input pixels.
// Works on 1-channel or 3-channel float images. dst is allocated if needed.
void convolve2d(const cv::Mat& src, cv::Mat& dst, const Kernel2D& k, const RunConfig& cfg);
// Same, but reuses a caller-owned padding buffer (avoids reallocating it on every call).
void convolve2d(const cv::Mat& src, cv::Mat& dst, const Kernel2D& k, const RunConfig& cfg,
                cv::Mat& padded);

// Separable convolution: a row pass then a column pass with the same 1D kernel.
// Same result as convolve2d with the outer-product kernel, but size*2 multiplies
// per pixel instead of size*size. Both passes use the same row or tile splitting.
void convolve_separable(const cv::Mat& src, cv::Mat& dst, const Kernel1D& k, const RunConfig& cfg);
void convolve_separable(const cv::Mat& src, cv::Mat& dst, const Kernel1D& k, const RunConfig& cfg,
                        cv::Mat& padded, cv::Mat& tmp);

// Sobel edge detection on a 1-channel image: |G| = sqrt(Gx^2 + Gy^2).
// Gx and Gy are computed in the same pass over each 3x3 neighbourhood.
void edge_detect(const cv::Mat& gray, cv::Mat& dst, const RunConfig& cfg);
void edge_detect(const cv::Mat& gray, cv::Mat& dst, const RunConfig& cfg, cv::Mat& padded);

// ---------------------------------------------------------------- filters by name

enum class Filter { Blur, BlurSeparable, Sharpen, Edge };

std::string filter_name(Filter f);       // "blur", "blur_sep", "sharpen", "edge"
bool parse_filter(const std::string& s, Filter& out);
std::string mode_name(Mode m);           // "sequential", "row", "tile"
std::string schedule_name(omp_sched_t s);
bool parse_schedule(const std::string& s, omp_sched_t& out);

// Kernel size used by a filter: blur_size for the blurs, 3 for sharpen and edge.
int filter_kernel_size(Filter f, int blur_size);

// Run one filter. Edge expects a 1-channel image; the others accept 1 or 3 channels.
// Buffers are reused between calls when the size matches, so repeated calls in a
// benchmark loop do not keep allocating memory.
class FilterRunner {
public:
    explicit FilterRunner(int blur_size = 15);
    void set_blur_size(int blur_size);
    int blur_size() const { return blur_size_; }

    void run(Filter f, const cv::Mat& src, cv::Mat& dst, const RunConfig& cfg);

private:
    int blur_size_;
    Kernel2D gauss2d_, sharpen_;
    Kernel1D gauss1d_;
    cv::Mat padded_, tmp_;   // reused work buffers
};

// ---------------------------------------------------------------- helpers

// 8-bit image (1 or 3 channels) -> float image with the same channels, values 0..255.
cv::Mat to_float(const cv::Mat& img8u);
// float image -> 8-bit image, values clamped to 0..255.
cv::Mat to_8u(const cv::Mat& imgf);
// colour float image -> 1-channel float image.
cv::Mat to_gray_float(const cv::Mat& imgf);

// A synthetic test picture with smooth gradients, sharp shapes, text and noise,
// so blur, sharpen and edge detection all have something visible to work on.
// Returns an 8-bit image (CV_8UC1 or CV_8UC3).
cv::Mat make_synthetic_image(int width, int height, int channels, unsigned seed = 42);

}  // namespace conv
