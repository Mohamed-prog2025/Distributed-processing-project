"""Charts built from the collected data (worker timeline and scalability)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def timeline_figure(monitor, title="Worker timeline"):
    """Returns a Figure (can be embedded in Tkinter / PyQt / Streamlit)."""
    t0 = monitor.start_time
    workers = sorted({r.worker for r in monitor.records})
    fig, ax = plt.subplots(figsize=(10, 1.5 + 0.5 * len(workers)))
    for y, worker in enumerate(workers):
        for r in (r for r in monitor.records if r.worker == worker):
            ax.broken_barh([(r.start - t0, r.duration)], (y - 0.4, 0.8),
                           facecolors=f"C{r.task_id % 10}", edgecolor="black", linewidth=0.5)
    for e in monitor.events:
        if e["event"] in ("worker_lost", "worker_joined"):
            lost = e["event"] == "worker_lost"
            ax.axvline(e["time"] - t0, color="red" if lost else "green", linestyle="--",
                       label=e["event"])
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        unique = dict(zip(labels, handles))
        ax.legend(unique.values(), unique.keys())
    ax.set_yticks(range(len(workers)), workers)
    ax.set_xlabel("Time (s)")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def scalability_figure(rows):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    series = sorted({(r["size"], r["mode"]) for r in rows if r["mode"] != "sequential"})
    for size, mode in series:
        pts = sorted((r["workers"], r["speedup"], r["efficiency"])
                     for r in rows if (r["size"], r["mode"]) == (size, mode))
        x = [p[0] for p in pts]
        for ax, i in zip(axes, (1, 2)):
            ax.plot(x, [p[i] for p in pts], marker="o", label=f"{mode}, {size:,}")
    workers = sorted({r["workers"] for r in rows})
    axes[0].plot(workers, workers, "k--", label="ideal")
    axes[1].axhline(1.0, color="black", linestyle="--", label="ideal")
    for ax, name in zip(axes, ("Speedup", "Efficiency")):
        ax.set_xlabel("Workers")
        ax.set_ylabel(name)
        ax.set_xticks(workers)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def save(fig, path):
    fig.savefig(path, dpi=150)
    plt.close(fig)
