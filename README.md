# Parallel Image Convolution and Filtering using OpenMP

PDC project, BCS-7B. Core filters, OpenMP parallelisation, separable blur, correctness test and benchmark harness.

## What's here

```
include/convolution.hpp   the library API (read this first)
src/convolution.cpp       filters + the OpenMP work splitting
src/test_correctness.cpp  checks every parallel config against sequential and OpenCV
src/benchmark.cpp         sweeps threads / schedules / chunks / tiles, writes CSV
src/gui.cpp               demo window: before/after, thread buttons, live timing
scripts/plot_results.py   turns a benchmark CSV into report graphs
CMakeLists.txt            build file
test_output/              before/after images from the correctness test
sample_results/           a short sample run (2-core cloud VM, only proves the pipeline works)
```

**Filters:** Gaussian blur (naive 2D), Gaussian blur (separable: row pass + column pass), sharpen (3x3), Sobel edge detection (3x3, gradient magnitude).

**Modes:** every filter runs as `sequential` (no OpenMP at all, the baseline), `row` (rows split across threads) or `tile` (square tiles split across threads, `collapse(2)`).

All work splitting lives in one function, `for_each_region` in `src/convolution.cpp`. It uses `schedule(runtime)` plus `omp_set_schedule()`, so the same compiled loop can be timed with static, dynamic and guided scheduling.

Because every mode does the same arithmetic per pixel, parallel output is **bit-for-bit identical** to sequential output. The correctness test checks this exactly.

## Build

Needs a C++17 compiler with OpenMP, CMake 3.16+ and OpenCV 4.

**Linux / WSL**
```
sudo apt install build-essential cmake libopencv-dev
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

**macOS** (Apple clang has no OpenMP)
```
brew install cmake opencv libomp llvm
cmake -S . -B build -DCMAKE_CXX_COMPILER=$(brew --prefix llvm)/bin/clang++
cmake --build build -j
```

**Windows (Visual Studio 2019 16.9+ or 2022)**: install OpenCV, set `OpenCV_DIR` to the folder containing `OpenCVConfig.cmake`, then build with CMake as above. CMake adds `/openmp:llvm` automatically, because MSVC's default OpenMP 2.0 lacks `collapse` and `omp_set_schedule`. Or just use WSL.

Always benchmark a **Release** build. Debug timings are meaningless.

## Run

**1. Correctness first**
```
./build/test_correctness                 # synthetic 1024x768 image
./build/test_correctness photo.jpg       # or your own image
```
Expect `ALL PASSED`. Before/after images land in `test_output/`.

**2. Benchmark**
```
./build/benchmark --size 4000x3000 --threads 1,2,4,8,16 --reps 5 --out results/run1.csv
```

Useful options (`./build/benchmark --help` for all):

| Option | Default | Meaning |
|---|---|---|
| `--size WxH` / `--image PATH` / `--dir PATH --limit N` | 4000x3000 synthetic | workload |
| `--gray` | off | 1-channel images, a third of the memory |
| `--experiments` | threads,schedule,tile,separable | which sweeps to run |
| `--filters` | blur,sharpen,edge | filters for threads/schedule/tile |
| `--threads` | 1,2,4,8,16 | thread counts |
| `--schedules` | static,dynamic,guided | OpenMP schedules |
| `--chunks` | 0,1,64 | chunk sizes, 0 = OpenMP default |
| `--tiles` | 16,32,64,128,256 | tile edge in pixels |
| `--blur-size` / `--blur-sizes` | 15 / 7,15,31 | Gaussian kernel size(s) |
| `--reps` | 3 | timed runs per config (after 1 warm-up) |

The full default sweep on a 4000x3000 image takes a while, mostly because the 1-thread naive blur at kernel 31 is slow. For a quick look first:
```
./build/benchmark --size 2000x1500 --experiments threads,separable --reps 3 --out results/quick.csv
```

**Large single image:** a 20000x20000 colour image is about 4.8 GB as float, before output buffers. Use `--gray` (about 1.6 GB per buffer) and make sure you have the RAM.

**Batch of images:** `--dir` loads up to `--limit` images into memory up front, so loading is never timed. The harness prints the memory it will need.

**3. Graphs** (needs Python with pandas and matplotlib)
```
python3 scripts/plot_results.py results/run1.csv --cores 4
```
PNGs go to `plots/run1/`. Set `--cores` to your number of physical cores.

**4. Demo GUI**
```
./build/gui                # images/landscape.png if present, else a generated picture
./build/gui photo.jpg      # your own image
```
Click a **filter** button and a **thread count** button to see the picture before and after, the sequential and parallel times, speedup and efficiency. Measuring runs on a second thread, so the window stays responsive. Each time shown is the middle of at least 3 runs (more for very fast filters), and the parallel run splits rows with static scheduling. Results are remembered until you press **Measure again**, and each thread button shows the speedup measured so far.

The window starts zoomed in 2x so the filter effects are visible. Click a picture to move the close-up, or use **Whole picture** and click to zoom into a spot. Keys: `z` zoom, `r` measure again, `s` save `gui_output.png`, `q` quit. Pictures larger than 1280 pixels are shrunk first, so GUI timings differ from the benchmark. Under WSL this needs WSLg (Windows 11).

## CSV columns

`experiment, filter, mode, width, height, channels, images, kernel_size, threads, schedule, chunk, tile, reps, median_ms, min_ms, seq_ms, speedup, efficiency, speedup_vs_naive_seq`

- `speedup` = sequential time of the same filter / this time. `efficiency` = speedup / threads.
- `speedup_vs_naive_seq` (separable experiment only) compares against the sequential **naive** blur, so it shows the combined gain of separable + threads.
- Each sequential baseline is measured once and appears as a `mode=sequential` row under the first experiment that needed it.
- A `<name>_meta.txt` file next to the CSV records the machine, compiler, OpenMP/OpenCV versions and the exact command.

## Getting clean numbers

- Plug in the laptop, close other apps, use a large image and `--reps 5`.
- Pin threads to cores: `export OMP_PROC_BIND=close OMP_PLACES=cores` (Linux/macOS) before running.
- Thread counts above your core count will flatten or drop. That's a valid result, but say so in the report. Hyperthreads also help less than real cores.
- Runs that finish in a few milliseconds (sharpen and edge on small images) are noisy. Use bigger images for those.

## What to expect (and how to explain it)

- **Blur (naive)** does about `k*k` multiplies per pixel, so it is compute-bound and should scale close to linearly with cores.
- **Sharpen and edge** do very little work per pixel, so they are limited by memory bandwidth and scale less well. That contrast is a good report point.
- **Static scheduling will likely win.** Every row costs the same, so static's zero-overhead equal split is ideal. Dynamic with chunk 1 pays for each row handout. Guided sits in between.
- **Separable blur** does `2k` multiplies instead of `k*k` (about 7x fewer at k=15), and the column pass adds whole rows at a time for cache-friendly access.
- **Tiles** mostly matter for cache behaviour. Very small tiles add scheduling overhead; very large ones leave threads idle at the end.
