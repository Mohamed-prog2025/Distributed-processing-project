"""Chart functions. Each one RETURNS a matplotlib Figure so the GUI can embed it."""
from matplotlib.figure import Figure

from results_loader import MODES, add_speedup

COLORS = {"sequential": "#6d4bc3", "multicore": "#e0559b", "distributed": "#d98a1f"}
MARKERS = {"sequential": "o", "multicore": "s", "distributed": "^"}


def _select(data, source, experiment):
    part = data[(data["source"] == source) & (data["experiment"] == experiment)]
    if part.empty:
        raise ValueError(f"no results for source={source!r}, experiment={experiment!r}")
    return part


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def execution_time_chart(data, source):
    """Chart 1: execution time of the three modes for each data size."""
    part = _select(data, source, "size")
    table = part.pivot_table(index="size", columns="mode", values="time_s")
    modes = [m for m in MODES if m in table.columns]
    fig = Figure(figsize=(9, 4.8), layout="constrained")
    ax = fig.subplots()
    width = 0.8 / len(modes)
    for i, mode in enumerate(modes):
        x = [k + (i - (len(modes) - 1) / 2) * width for k in range(len(table))]
        bars = ax.bar(x, table[mode], width, color=COLORS[mode], label=mode,
                      edgecolor="white", linewidth=1.5)
        ax.bar_label(bars, labels=[f"{v:.3g}" for v in table[mode]], fontsize=8, padding=2)
    ax.set_xticks(range(len(table)), [f"{int(s):,}" for s in table.index])
    ax.set_yscale("log")
    workers = sorted(part.loc[part["mode"] != "sequential", "workers"].unique())
    _style(ax, f"Execution time: {part['problem'].iloc[0]} ({source}, "
               f"{', '.join(str(int(w)) for w in workers)} workers)",
           "Data size", "Time in seconds (log scale)")
    ax.set_ylim(top=table[modes].max().max() * 4)       # head room for the legend
    ax.legend(frameon=False, ncols=3, loc="upper left")
    return fig


def speedup_efficiency_chart(data, source, size=None):
    """Chart 2: speedup and efficiency against the number of workers."""
    part = _select(add_speedup(data), source, "workers")
    size = size or part["size"].max()
    part = part[(part["size"] == size) & (part["mode"] != "sequential")]
    if part.empty:
        raise ValueError(f"no parallel results for size={size}")
    workers = sorted(part["workers"].unique())
    fig = Figure(figsize=(11, 4.6), layout="constrained")
    left, right = fig.subplots(1, 2)
    for mode in MODES[1:]:
        line = part[part["mode"] == mode].sort_values("workers")
        if line.empty:
            continue
        for ax, column in ((left, "speedup"), (right, "efficiency")):
            ax.plot(line["workers"], line[column], color=COLORS[mode], marker=MARKERS[mode],
                    linewidth=2, markersize=8, label=mode)
    left.axhline(1, color="#888", linestyle=":", label="same as sequential")
    right.axhline(1, color="#888", linestyle="--", label="ideal")
    for ax, name in ((left, "Speedup"), (right, "Efficiency")):
        _style(ax, name, "Workers", name)
        ax.set_xticks(workers)
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"{part['problem'].iloc[0]} ({source}), size = {int(size):,}")
    return fig


def chunk_size_chart(data, source):
    """Chart 3: effect of the chunk size on total execution time."""
    part = _select(data, source, "chunk")
    fig = Figure(figsize=(9, 4.8), layout="constrained")
    ax = fig.subplots()
    for mode in MODES:
        line = part[part["mode"] == mode].groupby("chunk_size")["time_s"].mean()
        if line.empty:
            continue
        ax.plot(line.index, line.values, color=COLORS[mode], marker=MARKERS[mode],
                linewidth=2, markersize=8, label=mode)
    sizes = sorted(part["chunk_size"].unique())
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(sizes, [f"{int(s):,}" for s in sizes])
    ax.minorticks_off()
    _style(ax, f"Effect of chunk size: {part['problem'].iloc[0]} ({source})",
           "Chunk size (log scale)", "Time in seconds (log scale)")
    ax.legend(frameon=False)
    return fig


def worker_timeline_chart(tasks, events=None, title="Worker timeline"):
    """Chart 4: which worker ran which task and when.

    tasks: table with columns worker, start, end. events: columns time, event, worker.
    A red dashed line marks the moment a worker was lost.
    """
    first = tasks.groupby("worker")["start"].min().sort_values()
    names = {worker: f"W{i + 1}" for i, worker in enumerate(first.index)}
    if events is not None:
        for worker in events["worker"]:
            names.setdefault(worker, f"W{len(names) + 1}")
    fig = Figure(figsize=(11, 1.8 + 0.5 * len(names)), layout="constrained")
    ax = fig.subplots()
    for row, worker in enumerate(names):
        own = tasks[tasks["worker"] == worker]
        ax.broken_barh(list(zip(own["start"], own["end"] - own["start"])), (row - 0.35, 0.7),
                       facecolors="#8e6fd8", edgecolor="white", linewidth=1)
    for event in ([] if events is None else events.to_dict("records")):
        lost = event["event"] == "worker_lost"
        ax.axvline(event["time"], color="#d03b3b" if lost else "#555", linestyle="--" if lost else ":")
        ax.annotate(f"{event['event']} {names[event['worker']]}", (event["time"], 1.0),
                    xycoords=("data", "axes fraction"), fontsize=8, ha="left", va="bottom")
    ax.set_yticks(range(len(names)), list(names.values()))
    ax.set_ylim(len(names) - 0.5, -0.5)          # keeps workers with no tasks visible
    ax.set_title(title, fontsize=11, pad=18)
    ax.set_xlabel("Time (s)")
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def density_chart(table, algorithm):
    """Effect of graph density: time of each mode against the number of edges."""
    fig = Figure(figsize=(9, 4.8), layout="constrained")
    ax = fig.subplots()
    for name, line in table.groupby("mode", sort=False):
        mode = {"multiprocessing": "multicore"}.get(name, name)
        ax.plot(line["edges"], line["total_time"], color=COLORS[mode], marker=MARKERS[mode],
                linewidth=2, markersize=8, label=mode)
    _style(ax, f"Effect of graph density: {algorithm} ({int(table['nodes'].iloc[0]):,} nodes)",
           "Number of edges", "Time in seconds")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    return fig
