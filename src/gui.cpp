// gui.cpp
// Demo window: pick a filter and a thread count with buttons, see the picture before
// and after, and compare the sequential time with the parallel time.
//
// Usage:
//   gui              opens images/landscape.png if it exists, else a generated picture
//   gui photo.jpg    uses your own image
//
// Mouse: click the buttons; click a picture to zoom into (or move to) that spot.
// Keys:  z = zoom / whole picture    r = measure again    s = save    q or Esc = quit
//
// How it stays responsive: the filtering runs on a second thread (std::async), so the
// main thread is always free to react to clicks. Only the main thread draws.
// OpenCV can only draw basic shapes, so each button is just a rectangle with text,
// and a click is checked against every rectangle.

#include "convolution.hpp"

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <future>
#include <string>
#include <vector>

using namespace conv;

// ------------------------------------------------------------------ fixed settings

static const char* WINDOW = "PDC - Parallel Image Convolution";
static const int BLUR_SIZE = 15;   // same blur size as the benchmark
static const int MAX_SIDE = 1280;  // bigger pictures are shrunk so the demo stays quick

static const Filter FILTERS[] = {Filter::Blur, Filter::BlurSeparable, Filter::Sharpen, Filter::Edge};
static const char* FILTER_LABELS[] = {"Blur", "Separable blur", "Sharpen", "Edges"};
static const int FILTER_COUNT = 4;

static const int THREAD_CHOICES[] = {1, 2, 4, 8, 12, 16};
static const int THREAD_COUNT = 6;

// Screen layout in pixels.
static const int SCREEN_WIDTH = 1240, SCREEN_HEIGHT = 780;
static const cv::Rect BEFORE_BOX(20, 232, 590, 400);
static const cv::Rect AFTER_BOX(630, 232, 590, 400);

// Colours are in OpenCV's blue, green, red order.
static const cv::Scalar BACKGROUND(30, 28, 26);
static const cv::Scalar BUTTON_GREY(64, 60, 56);
static const cv::Scalar BLUE(214, 120, 42);
static const cv::Scalar GREY_BAR(150, 145, 140);
static const cv::Scalar WHITE(245, 245, 245);
static const cv::Scalar SOFT_WHITE(180, 176, 170);

// ------------------------------------------------------------------ data

enum class Action { PickFilter, PickThreads, Zoom, MeasureAgain, Save, Quit };

struct Button {
    cv::Rect area;
    Action action;
    int index;  // which filter or thread choice (not used by the other buttons)
};

// Everything the window currently knows.
struct State {
    int filter = 0;        // selected filter
    int threads = 0;       // selected entry of THREAD_CHOICES
    bool zoomed = true;    // true = 2x close-up, false = whole picture
    double x = 0.5, y = 0.5;  // centre of the close-up, as a fraction of width and height
    cv::Rect shown;        // where the picture sits inside its box (needed for clicks)

    // Results are remembered, so going back to an earlier choice is instant.
    // The filtered picture is the same for every thread count, so one per filter is enough.
    cv::Mat outputs[FILTER_COUNT];
    double sequential_ms[FILTER_COUNT] = {};            // 0 = not measured yet
    double parallel_ms[FILTER_COUNT][THREAD_COUNT] = {};  // 0 = not measured yet

    std::string note;      // short message at the bottom
    cv::Point click;       // last mouse click
    bool clicked = false;  // true until the click has been handled
};

// What one background measurement produces.
struct Result {
    int filter = 0, threads = 0;
    double sequential_ms = 0;  // 0 if it was not measured this time
    double parallel_ms = 0;
    cv::Mat image;
};

// ------------------------------------------------------------------ measuring (second thread)

// Runs the filter once to warm up, then at least 3 times (more for very fast filters,
// until 200 ms have been measured or 15 runs are done) and returns the middle time.
static double measure_ms(FilterRunner& runner, Filter f, const cv::Mat& input, cv::Mat& output,
                         const RunConfig& cfg) {
    runner.run(f, input, output, cfg);  // warm-up: allocates memory and starts the threads

    std::vector<double> times;
    double total = 0;
    while (times.size() < 3 || (total < 200.0 && times.size() < 15)) {
        const double start = omp_get_wtime();
        runner.run(f, input, output, cfg);
        const double ms = (omp_get_wtime() - start) * 1000.0;  // seconds -> milliseconds
        times.push_back(ms);
        total += ms;
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

// Times one filter with one thread count. Runs on the second thread.
static Result run_measurement(int filter, int threads, bool need_sequential, cv::Mat color,
                              cv::Mat gray) {
    Result result;
    result.filter = filter;
    result.threads = threads;

    FilterRunner runner(BLUR_SIZE);
    const Filter f = FILTERS[filter];
    const cv::Mat& input = (f == Filter::Edge) ? gray : color;  // edge detection needs grey
    cv::Mat output;

    // Sequential baseline (no OpenMP at all).
    if (need_sequential) {
        RunConfig sequential;  // the default mode is Sequential
        result.sequential_ms = measure_ms(runner, f, input, output, sequential);
    }

    // Parallel version: rows split across the chosen number of threads.
    RunConfig parallel;
    parallel.mode = Mode::RowParallel;
    parallel.threads = THREAD_CHOICES[threads];
    parallel.schedule = omp_sched_static;
    result.parallel_ms = measure_ms(runner, f, input, output, parallel);

    result.image = to_8u(output);
    return result;
}

// ------------------------------------------------------------------ drawing (main thread)

static void draw_text(cv::Mat& screen, const std::string& s, cv::Point at, double size = 0.6,
                      cv::Scalar colour = WHITE, int thickness = 1) {
    cv::putText(screen, s, at, cv::FONT_HERSHEY_DUPLEX, size, colour, thickness, cv::LINE_AA);
}

// Draws text centred in a rectangle, moved down by "shift" pixels.
static void draw_centred(cv::Mat& screen, const std::string& s, const cv::Rect& r, double size,
                         cv::Scalar colour, int shift = 0) {
    int baseline = 0;
    const cv::Size t = cv::getTextSize(s, cv::FONT_HERSHEY_DUPLEX, size, 1, &baseline);
    draw_text(screen, s, {r.x + (r.width - t.width) / 2, r.y + (r.height + t.height) / 2 + shift},
              size, colour);
}

static std::vector<Button> make_buttons() {
    std::vector<Button> buttons;
    for (int i = 0; i < FILTER_COUNT; ++i)
        buttons.push_back({cv::Rect(130 + i * 200, 54, 190, 40), Action::PickFilter, i});
    for (int i = 0; i < THREAD_COUNT; ++i)
        buttons.push_back({cv::Rect(130 + i * 132, 104, 122, 50), Action::PickThreads, i});
    buttons.push_back({cv::Rect(130, 166, 190, 36), Action::Zoom, 0});
    buttons.push_back({cv::Rect(330, 166, 190, 36), Action::MeasureAgain, 0});
    buttons.push_back({cv::Rect(530, 166, 190, 36), Action::Save, 0});
    buttons.push_back({cv::Rect(1100, 166, 120, 36), Action::Quit, 0});
    return buttons;
}

static std::string format(const char* pattern, double value) {
    char text[64];
    std::snprintf(text, sizeof text, pattern, value);
    return text;
}

static void draw_buttons(cv::Mat& screen, const std::vector<Button>& buttons, const State& s) {
    for (const Button& b : buttons) {
        const bool selected = (b.action == Action::PickFilter && b.index == s.filter) ||
                              (b.action == Action::PickThreads && b.index == s.threads);
        cv::rectangle(screen, b.area, selected ? BLUE : BUTTON_GREY, cv::FILLED);

        if (b.action == Action::PickThreads) {
            // Top line: thread count. Bottom line: speedup, once it has been measured.
            const int n = THREAD_CHOICES[b.index];
            const std::string name = std::to_string(n) + (n == 1 ? " thread" : " threads");
            const double ms = s.parallel_ms[s.filter][b.index];
            const double seq = s.sequential_ms[s.filter];
            const std::string speedup = (seq > 0 && ms > 0) ? format("%.2fx", seq / ms) : std::string("-");
            draw_centred(screen, name, b.area, 0.55, WHITE, -10);
            draw_centred(screen, speedup, b.area, 0.5, selected ? WHITE : SOFT_WHITE, 13);
        } else {
            std::string label;
            if (b.action == Action::PickFilter) label = FILTER_LABELS[b.index];
            if (b.action == Action::Zoom) label = s.zoomed ? "Whole picture" : "Zoom in";
            if (b.action == Action::MeasureAgain) label = "Measure again";
            if (b.action == Action::Save) label = "Save result";
            if (b.action == Action::Quit) label = "Quit";
            draw_centred(screen, label, b.area, 0.55, WHITE);
        }
    }
}

// The part of the picture shown in the close-up: half the box size, so it is enlarged 2x.
static cv::Rect zoom_region(const cv::Mat& img, const State& s) {
    const int w = std::min(img.cols, BEFORE_BOX.width / 2);
    const int h = std::min(img.rows, BEFORE_BOX.height / 2);
    const int left = std::clamp((int)(s.x * img.cols) - w / 2, 0, img.cols - w);
    const int top = std::clamp((int)(s.y * img.rows) - h / 2, 0, img.rows - h);
    return {left, top, w, h};
}

// Draws one picture (close-up or whole) in the middle of its box.
static void draw_picture(cv::Mat& screen, const cv::Rect& box, const cv::Mat& img, State& s) {
    cv::Mat piece;
    if (s.zoomed) {
        // INTER_NEAREST repeats pixels, so enlarging adds no smoothing of its own.
        cv::resize(img(zoom_region(img, s)), piece, cv::Size(), 2, 2, cv::INTER_NEAREST);
    } else {
        const double scale = std::min({1.0, (double)box.width / img.cols, (double)box.height / img.rows});
        cv::resize(img, piece, cv::Size(), scale, scale, cv::INTER_AREA);
    }
    // Grey pictures are turned into 3 channels so they fit on the colour screen.
    if (piece.channels() == 1) cv::cvtColor(piece, piece, cv::COLOR_GRAY2BGR);

    s.shown = cv::Rect((box.width - piece.cols) / 2, (box.height - piece.rows) / 2, piece.cols, piece.rows);
    piece.copyTo(screen(cv::Rect(box.x + s.shown.x, box.y + s.shown.y, piece.cols, piece.rows)));
}

// One timing line: a name, a bar whose length shows the time, and the number.
static void draw_bar(cv::Mat& screen, int y, const std::string& name, double ms, double longest,
                     cv::Scalar colour) {
    draw_text(screen, name, {20, y + 17}, 0.55);
    if (ms <= 0) {
        draw_text(screen, "measuring...", {290, y + 17}, 0.55, SOFT_WHITE);
        return;
    }
    const int length = std::max(3, (int)(560 * ms / longest));
    cv::rectangle(screen, cv::Rect(290, y, length, 24), colour, cv::FILLED);
    draw_text(screen, format("%.1f ms", ms), {300 + length, y + 17}, 0.55);
}

static void draw_screen(const cv::Mat& original, State& s, const std::vector<Button>& buttons) {
    cv::Mat screen(SCREEN_HEIGHT, SCREEN_WIDTH, CV_8UC3, BACKGROUND);

    draw_text(screen, "Parallel Image Convolution with OpenMP", {20, 34}, 0.8);
    draw_text(screen, "Filter", {20, 80}, 0.6, SOFT_WHITE);
    draw_text(screen, "Threads", {20, 135}, 0.6, SOFT_WHITE);
    draw_buttons(screen, buttons, s);

    draw_text(screen, "Before", {BEFORE_BOX.x, 224}, 0.55, SOFT_WHITE);
    draw_text(screen, std::string("After: ") + FILTER_LABELS[s.filter], {AFTER_BOX.x, 224}, 0.55, SOFT_WHITE);
    draw_picture(screen, BEFORE_BOX, original, s);
    if (s.outputs[s.filter].empty()) {
        draw_centred(screen, "Working...", AFTER_BOX, 0.8, SOFT_WHITE);
    } else {
        draw_picture(screen, AFTER_BOX, s.outputs[s.filter], s);
    }

    // Timings for the current choice.
    const double seq = s.sequential_ms[s.filter];
    const double par = s.parallel_ms[s.filter][s.threads];
    const int n = THREAD_CHOICES[s.threads];
    const double longest = std::max({seq, par, 0.001});
    draw_bar(screen, 650, "Sequential (no OpenMP)", seq, longest, GREY_BAR);
    draw_bar(screen, 688, "Parallel, " + std::to_string(n) + (n == 1 ? " thread" : " threads"), par,
             longest, BLUE);
    if (seq > 0 && par > 0) {
        draw_text(screen, format("%.2fx", seq / par), {1010, 678}, 1.5, WHITE, 2);
        draw_text(screen, format("speedup, efficiency %.0f%%", 100.0 * seq / par / n), {980, 710}, 0.5,
                  SOFT_WHITE);
    }

    draw_text(screen, s.note, {20, 755}, 0.5, SOFT_WHITE);
    cv::imshow(WINDOW, screen);
}

// ------------------------------------------------------------------ input

// OpenCV calls this for mouse events. It only remembers the click; the main loop acts on it.
static void on_mouse(int event, int x, int y, int, void* data) {
    if (event != cv::EVENT_LBUTTONDOWN) return;
    State& s = *static_cast<State*>(data);
    s.click = {x, y};
    s.clicked = true;
}

// A click on either picture zooms into that spot (or moves the close-up there).
static void click_picture(const cv::Mat& original, State& s) {
    for (const cv::Rect& box : {BEFORE_BOX, AFTER_BOX}) {
        const cv::Point inside = s.click - box.tl() - s.shown.tl();  // position on the picture
        if (!cv::Rect(0, 0, s.shown.width, s.shown.height).contains(inside)) continue;
        if (s.zoomed) {
            const cv::Rect region = zoom_region(original, s);
            s.x = (region.x + inside.x / 2.0) / original.cols;
            s.y = (region.y + inside.y / 2.0) / original.rows;
        } else {
            s.x = (double)inside.x / s.shown.width;
            s.y = (double)inside.y / s.shown.height;
            s.zoomed = true;
        }
        return;
    }
}

static void save_result(State& s) {
    if (s.outputs[s.filter].empty()) {
        s.note = "Nothing to save yet.";
    } else if (cv::imwrite("gui_output.png", s.outputs[s.filter])) {
        s.note = "Saved gui_output.png";
    } else {
        s.note = "Could not save gui_output.png";
    }
}

// Forget the timings of the current filter, so the main loop measures them again.
static void measure_again(State& s) {
    s.sequential_ms[s.filter] = 0;
    for (double& ms : s.parallel_ms[s.filter]) ms = 0;
}

// ------------------------------------------------------------------ main

int main(int argc, char** argv) {
    // 1. Load the picture.
    const std::string path = argc > 1 ? argv[1] : "images/landscape.png";
    cv::Mat img8 = cv::imread(path, cv::IMREAD_COLOR);
    if (img8.empty()) {
        if (argc > 1) {
            std::fprintf(stderr, "could not read %s\n", path.c_str());
            return 1;
        }
        img8 = make_synthetic_image(1280, 800, 3);
    }
    const int longest_side = std::max(img8.cols, img8.rows);
    if (longest_side > MAX_SIDE) {
        const double scale = (double)MAX_SIDE / longest_side;
        cv::resize(img8, img8, cv::Size(), scale, scale, cv::INTER_AREA);
    }

    // The filters work on float images.
    const cv::Mat color = to_float(img8);
    const cv::Mat gray = to_gray_float(color);

    const std::string info = "Picture " + std::to_string(img8.cols) + " x " + std::to_string(img8.rows) +
                             ", " + std::to_string(omp_get_num_procs()) + " logical processors.  ";

    // 2. Create the window. WINDOW_GUI_NORMAL hides OpenCV's extra toolbar.
    cv::namedWindow(WINDOW, cv::WINDOW_AUTOSIZE | cv::WINDOW_GUI_NORMAL);
    cv::moveWindow(WINDOW, 40, 40);

    State state;
    const std::vector<Button> buttons = make_buttons();
    state.note = info + "Click a picture to zoom or move.";
    draw_screen(img8, state, buttons);
    cv::setMouseCallback(WINDOW, on_mouse, &state);
    cv::waitKey(100);
    // Some window systems cannot tell us whether the window is still open, so check once.
    const bool can_detect_close = cv::getWindowProperty(WINDOW, cv::WND_PROP_VISIBLE) >= 1;

    std::future<Result> job;  // the measurement running on the second thread, if any

    // 3. Main loop.
    while (true) {
        bool redraw = false;

        // Has the background measurement finished? Then store what it found.
        if (job.valid() && job.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
            const Result r = job.get();
            if (r.sequential_ms > 0) state.sequential_ms[r.filter] = r.sequential_ms;
            state.parallel_ms[r.filter][r.threads] = r.parallel_ms;
            state.outputs[r.filter] = r.image;
            state.note = info + "Click a picture to zoom or move.";
            redraw = true;
        }

        // Is the current choice still unmeasured, and the second thread free? Start it.
        const bool need_sequential = state.sequential_ms[state.filter] == 0;
        if (!job.valid() && (need_sequential || state.parallel_ms[state.filter][state.threads] == 0)) {
            job = std::async(std::launch::async, run_measurement, state.filter, state.threads,
                             need_sequential, color, gray);
            state.note = info + "Measuring " + FILTER_LABELS[state.filter] + "...";
            redraw = true;
        }

        // Wait a moment; this is also when OpenCV handles the mouse and keyboard.
        const int key = cv::waitKey(redraw ? 1 : 30) & 0xFF;
        if (can_detect_close && cv::getWindowProperty(WINDOW, cv::WND_PROP_VISIBLE) < 1) break;

        bool quit = (key == 'q' || key == 27);  // 27 is the Esc key
        if (key == 'z') { state.zoomed = !state.zoomed; redraw = true; }
        if (key == 'r') { measure_again(state); redraw = true; }
        if (key == 's') { save_result(state); redraw = true; }

        if (state.clicked) {
            state.clicked = false;
            redraw = true;
            bool on_button = false;
            for (const Button& b : buttons) {
                if (!b.area.contains(state.click)) continue;
                on_button = true;
                if (b.action == Action::PickFilter) state.filter = b.index;
                if (b.action == Action::PickThreads) state.threads = b.index;
                if (b.action == Action::Zoom) state.zoomed = !state.zoomed;
                if (b.action == Action::MeasureAgain) measure_again(state);
                if (b.action == Action::Save) save_result(state);
                if (b.action == Action::Quit) quit = true;
            }
            if (!on_button) click_picture(img8, state);
        }

        if (quit) break;
        if (redraw) draw_screen(img8, state, buttons);
    }

    cv::destroyAllWindows();
    cv::waitKey(1);                  // lets the window actually disappear
    if (job.valid()) job.wait();     // let a running measurement finish before exiting
    return 0;
}
