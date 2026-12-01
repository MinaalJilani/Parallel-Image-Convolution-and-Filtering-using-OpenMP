"""Turn a benchmark CSV into the report graphs (PNG files).

Usage:
    python scripts/plot_results.py results/full.csv --cores 10

Pictures are saved in plots/<csv name>/, for example plots/full/.
--cores is the number of PHYSICAL cores in your CPU. It only draws a guide line.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw straight to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter

# One fixed colour and marker per thing, so every graph reads the same way.
# The different marker shapes keep lines apart even in a black and white print.
FILTERS = {
    "blur": ("Gaussian blur", "#2a78d6", "o"),
    "sharpen": ("Sharpen", "#eb6834", "s"),
    "edge": ("Sobel edge", "#1baf7a", "^"),
    "blur_sep": ("Separable blur", "#eb6834", "s"),
}
SCHEDULES = {"static": "#2a78d6", "dynamic": "#eb6834", "guided": "#1baf7a"}
# Thread counts have an order, so they go from light blue to dark blue.
BLUES = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]
MARKERS = ["o", "s", "^", "D", "v"]

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,   # keep grid lines behind the data
    "grid.color": "#e1e0d9",
    "lines.linewidth": 2,
    "legend.frameon": False,
})


def save(fig, folder, name):
    path = folder / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def read_logical_processors(csv_path):
    """The benchmark writes <name>_meta.txt next to the CSV. Read one line from it."""
    meta = csv_path.with_name(csv_path.stem + "_meta.txt")
    if meta.exists():
        for line in meta.read_text().splitlines():
            if line.startswith("logical_processors:"):
                return int(line.split(":")[1])
    return None


# ------------------------------------------------ 1. speedup and efficiency

def plot_threads(df, folder, size_text, cores, logical):
    data = df[(df.experiment == "threads") & (df["mode"] == "row")]
    if data.empty:
        print("no 'threads' rows, skipping speedup and efficiency")
        return
    thread_counts = sorted(data.threads.unique())

    for column, ylabel, filename in [
        ("speedup", "Speedup (sequential time / parallel time)", "speedup_vs_threads.png"),
        ("efficiency", "Efficiency (speedup / threads)", "efficiency_vs_threads.png"),
    ]:
        fig, ax = plt.subplots(figsize=(6.5, 4.2))

        # Ideal case: N threads are N times faster, so efficiency stays at 1.
        ideal = thread_counts if column == "speedup" else [1] * len(thread_counts)
        ax.plot(thread_counts, ideal, "--", color="#898781", label="Ideal")

        for key, (label, colour, marker) in FILTERS.items():
            part = data[data["filter"] == key].sort_values("threads")
            if not part.empty:
                ax.plot(part.threads, part[column], marker=marker, color=colour, label=label)

        # Cut the y axis near the measured values, otherwise the ideal line squashes them.
        top = data[column].max() * (1.5 if column == "speedup" else 1.15)
        if column == "efficiency":
            top = max(top, 1.1)
        ax.set_ylim(0, top)

        # Vertical guide lines showing where the hardware runs out.
        for value, style, text in [(cores, "-.", "physical cores"),
                                   (logical, ":", "logical processors")]:
            if value and value <= max(thread_counts):
                ax.axvline(value, color="#52514e", linestyle=style, linewidth=1,
                           label=f"{value} {text}")

        ax.set_xticks(thread_counts)
        ax.set_xlabel("Threads")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{column.capitalize()} vs threads ({size_text}, row-parallel, static)")
        # The legend goes under the graph so it never covers a line.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=9)
        save(fig, folder, filename)


# ------------------------------------------------ 2. scheduling comparison

def plot_schedules(df, folder, size_text):
    data = df[df.experiment == "schedule"]
    if data.empty:
        print("no 'schedule' rows, skipping scheduling comparison")
        return
    filters = [f for f in FILTERS if f in set(data["filter"])]
    chunks = sorted(data.chunk.unique())
    width = 0.26  # width of one bar

    # One picture per thread count. With 1 thread there is nothing to schedule.
    for threads in sorted(t for t in data.threads.unique() if t > 1):
        fig, axes = plt.subplots(1, len(filters), figsize=(3.4 * len(filters), 3.6), squeeze=False)
        for ax, key in zip(axes[0], filters):
            part = data[(data["filter"] == key) & (data.threads == threads)]
            for i, (schedule, colour) in enumerate(SCHEDULES.items()):
                rows = part[part.schedule == schedule].set_index("chunk").reindex(chunks)
                x = [c + (i - 1) * width for c in range(len(chunks))]
                ax.bar(x, rows.median_ms, width * 0.9, color=colour, label=schedule)
                # The thin black line goes down to the fastest run: it shows timing noise.
                ax.errorbar(x, rows.median_ms, yerr=[rows.median_ms - rows.min_ms, 0 * rows.min_ms],
                            fmt="none", ecolor="#0b0b0b", elinewidth=1, capsize=2)
            ax.set_xticks(range(len(chunks)))
            ax.set_xticklabels(["default" if c == 0 else str(c) for c in chunks])
            ax.set_xlabel("Chunk size (rows)")
            ax.set_title(FILTERS[key][0])
            ax.grid(axis="x", visible=False)
        axes[0][0].set_ylabel("Median time (ms), lower is better")
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
        fig.suptitle(f"Scheduling policies with {threads} threads ({size_text})")
        fig.tight_layout()
        save(fig, folder, f"scheduling_{threads}_threads.png")


# ------------------------------------------------ 3. tile size comparison

def plot_tiles(df, folder, size_text):
    data = df[df.experiment == "tile"]
    data = data[data["mode"] == "tile"]
    if data.empty:
        print("no 'tile' rows, skipping tile size comparison")
        return
    filters = [f for f in FILTERS if f in set(data["filter"])]
    tiles = sorted(data.tile.unique())
    thread_counts = sorted(data.threads.unique())

    fig, axes = plt.subplots(1, len(filters), figsize=(3.4 * len(filters), 3.6), squeeze=False)
    for ax, key in zip(axes[0], filters):
        for i, threads in enumerate(thread_counts):
            part = data[(data["filter"] == key) & (data.threads == threads)].sort_values("tile")
            positions = [tiles.index(t) for t in part.tile]  # evenly spaced tile sizes
            ax.plot(positions, part.speedup, color=BLUES[i % len(BLUES)],
                    marker=MARKERS[i % len(MARKERS)], label=f"{threads} thread(s)")
        ax.set_xticks(range(len(tiles)))
        ax.set_xticklabels(tiles)
        ax.set_xlabel("Tile edge (pixels)")
        ax.set_title(FILTERS[key][0])
        ax.set_ylim(0, data[data["filter"] == key].speedup.max() * 1.1)
    axes[0][0].set_ylabel("Speedup over sequential")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(thread_counts), bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"Effect of tile size ({size_text}, tile-parallel, static)")
    fig.tight_layout()
    save(fig, folder, "tile_size.png")


# ------------------------------------------------ 4. naive vs separable blur

def plot_separable(df, folder, size_text):
    data = df[df.experiment == "separable"]
    if data.empty:
        print("no 'separable' rows, skipping naive vs separable blur")
        return
    kernels = sorted(data.kernel_size.unique())

    # 4a. One thread, no OpenMP. The benchmark measures each sequential baseline only
    # once, so it may be filed under another experiment: search the whole table.
    seq = df[df["mode"] == "sequential"].set_index(["filter", "kernel_size"]).median_ms
    naive = [seq[("blur", k)] for k in kernels]
    separable = [seq[("blur_sep", k)] for k in kernels]

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    x = range(len(kernels))
    ax.bar([i - 0.2 for i in x], naive, 0.38, color=FILTERS["blur"][1], label="Naive 2D")
    ax.bar([i + 0.2 for i in x], separable, 0.38, color=FILTERS["blur_sep"][1], label="Separable")
    for i, (a, b) in enumerate(zip(naive, separable)):
        ax.text(i + 0.2, b, f"{a / b:.1f}x\nfaster", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{k} x {k}" for k in kernels])
    ax.set_xlabel("Kernel size")
    ax.set_ylabel("Sequential median time (ms)")
    ax.set_title(f"Naive vs separable Gaussian blur, sequential ({size_text})")
    ax.grid(axis="x", visible=False)
    ax.legend()
    save(fig, folder, "blur_naive_vs_separable.png")

    # 4b. The same two methods with more threads.
    fig, axes = plt.subplots(1, len(kernels), figsize=(3.4 * len(kernels), 3.6),
                             sharey=True, squeeze=False)
    for ax, k in zip(axes[0], kernels):
        for key, name in [("blur", "Naive 2D"), ("blur_sep", "Separable")]:
            part = data[(data["mode"] == "row") & (data.kernel_size == k)
                        & (data["filter"] == key)].sort_values("threads")
            ax.plot(part.threads, part.median_ms, color=FILTERS[key][1],
                    marker=FILTERS[key][2], label=name)
        ax.set_yscale("log")  # equal distances mean equal ratios, so both methods stay readable
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))  # ticks at 10, 20, 50, 100...
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))  # plain numbers, not 10^2
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks(sorted(data[data["mode"] == "row"].threads.unique()))
        ax.set_xlabel("Threads")
        ax.set_title(f"Kernel {k} x {k}")
    axes[0][0].set_ylabel("Median time (ms, log scale)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"Naive vs separable blur with threads ({size_text}, static)")
    fig.tight_layout()
    save(fig, folder, "blur_naive_vs_separable_threads.png")


# ------------------------------------------------ main

def main():
    parser = argparse.ArgumentParser(description="Plot benchmark results.")
    parser.add_argument("csv", type=Path, help="CSV file written by the benchmark")
    parser.add_argument("--out", type=Path, help="folder for the PNGs (default: plots/<csv name>)")
    parser.add_argument("--cores", type=int, help="physical cores, drawn as a guide line")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    folder = args.out or Path("plots") / args.csv.stem
    folder.mkdir(parents=True, exist_ok=True)

    first = df.iloc[0]
    size_text = f"{first.width} x {first.height}"
    if first.images > 1:
        size_text += f", {first.images} images"

    plot_threads(df, folder, size_text, args.cores, read_logical_processors(args.csv))
    plot_schedules(df, folder, size_text)
    plot_tiles(df, folder, size_text)
    plot_separable(df, folder, size_text)


if __name__ == "__main__":
    main()
