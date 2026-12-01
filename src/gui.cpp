// gui.cpp
// Demo window: the original image on the left, the filtered image on the right,
// a slider to pick the filter, a slider for the thread count, and the measured time.
//
// Usage:
//   gui              uses a generated test picture
//   gui photo.jpg    uses your own image
//
// The window starts zoomed in (2x) so the effect of each filter is easy to see.
// Keys:  z = zoom / whole picture    r = measure again    s = save the filtered image
//        q or Esc = quit
// In the whole-picture view, click on a picture to zoom into that spot.

#include "convolution.hpp"

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

using namespace conv;

static const char* WINDOW = "PDC - Parallel Image Convolution";
static const int PANEL = 600;        // each picture fits in a PANEL x PANEL square
static const int ZOOM_HEIGHT = 450;  // height of the close-up view
static const int TEXT_HEIGHT = 110;  // black strip at the top for the text
static const int BLUR_SIZE = 15;     // same blur size as the benchmark

// The "Filter" slider position (0 to 3) picks one entry from these two lists.
static const Filter FILTERS[] = {Filter::Blur, Filter::BlurSeparable, Filter::Sharpen, Filter::Edge};
static const char* FILTER_LABELS[] = {"Gaussian blur, naive 15x15", "Gaussian blur, separable 15x15",
                                      "Sharpen 3x3", "Sobel edge detection"};

// Runs the filter once to warm up, then 3 more times, and returns the middle time.
// A single run can be unlucky (another program wakes up), the middle of 3 is steadier.
static double measure_ms(FilterRunner& runner, Filter f, const cv::Mat& input, cv::Mat& output,
                         const RunConfig& cfg) {
    runner.run(f, input, output, cfg);  // warm-up: allocates memory and starts the threads

    std::vector<double> times;
    for (int i = 0; i < 3; ++i) {
        const double start = omp_get_wtime();
        runner.run(f, input, output, cfg);
        times.push_back((omp_get_wtime() - start) * 1000.0);  // seconds -> milliseconds
    }
    std::sort(times.begin(), times.end());
    return times[1];
}

// What part of the picture is on screen.
struct View {
    bool zoomed = true;        // true = 2x close-up, false = whole picture
    double x = 0.5, y = 0.5;   // centre of the close-up, as a fraction of width and height
    cv::Size panel;            // size of each picture on screen (needed to understand clicks)
    bool redraw = true;        // set when the screen must be drawn again
};

// Makes the picture for one panel: either the whole image shrunk to fit, or a small
// piece around (view.x, view.y) enlarged 2 times. Only the display changes; the
// filters always work on the full image.
static cv::Mat make_panel(const cv::Mat& img8, const View& view) {
    cv::Mat panel;
    if (view.zoomed) {
        const int w = std::min(img8.cols, PANEL / 2);
        const int h = std::min(img8.rows, ZOOM_HEIGHT / 2);
        const int left = std::clamp((int)(view.x * img8.cols) - w / 2, 0, img8.cols - w);
        const int top = std::clamp((int)(view.y * img8.rows) - h / 2, 0, img8.rows - h);
        // INTER_NEAREST repeats pixels, so enlarging adds no smoothing of its own.
        cv::resize(img8(cv::Rect(left, top, w, h)), panel, cv::Size(), 2, 2, cv::INTER_NEAREST);
    } else {
        const double scale = std::min({1.0, (double)PANEL / img8.cols, (double)PANEL / img8.rows});
        cv::resize(img8, panel, cv::Size(), scale, scale, cv::INTER_AREA);
    }
    // Grey pictures are turned into 3 channels so they fit on the colour screen.
    if (panel.channels() == 1) cv::cvtColor(panel, panel, cv::COLOR_GRAY2BGR);
    return panel;
}

// Called by OpenCV for mouse events: a click on the whole picture zooms in there.
static void on_mouse(int event, int mouse_x, int mouse_y, int, void* data) {
    if (event != cv::EVENT_LBUTTONDOWN) return;
    View& view = *static_cast<View*>(data);
    const int px = mouse_x % PANEL;          // same spot whether left or right was clicked
    const int py = mouse_y - TEXT_HEIGHT;
    if (view.zoomed || py < 0 || px >= view.panel.width || py >= view.panel.height) return;
    view.x = (double)px / view.panel.width;
    view.y = (double)py / view.panel.height;
    view.zoomed = true;
    view.redraw = true;
}

// Draws the text strip and the two pictures into one image and shows it.
// "after" may be empty (nothing filtered yet), then the right side stays black.
static void show(const cv::Mat& original, const cv::Mat& filtered, View& view,
                 const std::vector<std::string>& lines) {
    const cv::Mat before = make_panel(original, view);
    const cv::Mat after = filtered.empty() ? cv::Mat::zeros(before.size(), before.type())
                                           : make_panel(filtered, view);
    view.panel = before.size();

    cv::Mat screen(TEXT_HEIGHT + before.rows, 2 * PANEL, CV_8UC3, cv::Scalar(0, 0, 0));
    for (int i = 0; i < (int)lines.size(); ++i) {
        cv::putText(screen, lines[i], cv::Point(10, 25 + 25 * i), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                    cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    }
    // screen(rectangle) is a window into the big image; copyTo pastes a picture there.
    before.copyTo(screen(cv::Rect(0, TEXT_HEIGHT, before.cols, before.rows)));
    after.copyTo(screen(cv::Rect(PANEL, TEXT_HEIGHT, after.cols, after.rows)));
    cv::imshow(WINDOW, screen);
}

int main(int argc, char** argv) {
    // 1. Load the image.
    cv::Mat img8;
    if (argc > 1) {
        img8 = cv::imread(argv[1], cv::IMREAD_COLOR);
        if (img8.empty()) {
            std::fprintf(stderr, "could not read %s\n", argv[1]);
            return 1;
        }
    } else {
        img8 = make_synthetic_image(1600, 1200, 3);
    }

    // The filters work on float images, and edge detection needs a grey one.
    const cv::Mat color = to_float(img8);
    const cv::Mat gray = to_gray_float(color);

    cv::Mat result;  // full-size filtered image (empty until the first run)
    View view;

    // 2. Create the window and the two sliders.
    const int processors = omp_get_num_procs();
    const int max_threads = std::max(16, processors);

    cv::namedWindow(WINDOW, cv::WINDOW_AUTOSIZE);
    cv::moveWindow(WINDOW, 40, 40);  // open near the top-left so the whole window is on screen
    cv::createTrackbar("Filter", WINDOW, nullptr, 3);
    cv::createTrackbar("Threads", WINDOW, nullptr, max_threads);
    cv::setTrackbarMin("Threads", WINDOW, 1);
    cv::setTrackbarPos("Threads", WINDOW, 1);
    cv::setMouseCallback(WINDOW, on_mouse, &view);

    show(img8, result, view, {"Starting..."});
    cv::waitKey(100);
    // Some window systems cannot tell us whether the window is still open, so check once.
    const bool can_detect_close = cv::getWindowProperty(WINDOW, cv::WND_PROP_VISIBLE) >= 1;

    FilterRunner runner(BLUR_SIZE);
    double sequential_ms[4] = {0, 0, 0, 0};  // one per filter, 0 = not measured yet
    int shown_filter = -1, shown_threads = -1;  // -1 forces a run the first time
    std::vector<std::string> lines;             // the text currently on screen

    // 3. Main loop: whenever a slider has moved, filter again and show the new timing.
    while (true) {
        const int filter = cv::getTrackbarPos("Filter", WINDOW);
        const int threads = cv::getTrackbarPos("Threads", WINDOW);
        if (filter < 0 || threads < 0) break;  // the sliders are gone: window was closed

        if (filter != shown_filter || threads != shown_threads) {
            shown_filter = filter;
            shown_threads = threads;

            const std::string title = "Filter " + std::to_string(filter) + ": " + FILTER_LABELS[filter];
            show(img8, result, view, {title, "Filtering, please wait..."});
            cv::waitKey(1);  // lets the window redraw before the slow part starts

            const Filter f = FILTERS[filter];
            const cv::Mat& input = (f == Filter::Edge) ? gray : color;
            cv::Mat output;

            // Sequential baseline (no OpenMP): measured once per filter, then remembered.
            if (sequential_ms[filter] == 0) {
                RunConfig sequential;  // the default mode is Sequential
                sequential_ms[filter] = measure_ms(runner, f, input, output, sequential);
            }

            // Parallel version: rows split across the chosen number of threads.
            RunConfig parallel;
            parallel.mode = Mode::RowParallel;
            parallel.threads = threads;
            parallel.schedule = omp_sched_static;
            const double parallel_ms = measure_ms(runner, f, input, output, parallel);

            result = to_8u(output);

            char thread_line[128], time_line[128];
            std::snprintf(thread_line, sizeof thread_line,
                          "Threads: %d   (this machine has %d logical processors)", threads, processors);
            std::snprintf(time_line, sizeof time_line,
                          "Sequential: %.1f ms    Parallel: %.1f ms    Speedup: %.2fx",
                          sequential_ms[filter], parallel_ms, sequential_ms[filter] / parallel_ms);
            lines = {title, thread_line, time_line,
                     "Left: before   Right: after    z = zoom/whole   r = time again   s = save   q = quit"};
            view.redraw = true;
        }

        if (view.redraw) {
            show(img8, result, view, lines);
            view.redraw = false;
        }

        // 4. Wait a moment for a key press (this also keeps the window responsive).
        const int key = cv::waitKey(50) & 0xFF;
        if (key == 'q' || key == 27) break;  // 27 is the Esc key
        if (key == 'z') {
            view.zoomed = !view.zoomed;
            view.redraw = true;
        }
        if (key == 'r') {
            sequential_ms[shown_filter] = 0;  // measure the baseline again too
            shown_filter = -1;
        }
        if (key == 's' && !result.empty()) {
            cv::imwrite("gui_output.png", result);
            std::printf("saved gui_output.png\n");
        }
        if (can_detect_close && cv::getWindowProperty(WINDOW, cv::WND_PROP_VISIBLE) < 1) break;
    }

    cv::destroyAllWindows();
    return 0;
}
