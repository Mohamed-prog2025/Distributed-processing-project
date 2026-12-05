
import tkinter as tk
from datetime import datetime
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from dashboard_data import load_all

# ---------------------------------------------------------------- الألوان والخط
SIDEBAR, SIDEBAR_HOVER = "#e9defc", "#d8c7f8"          # بنفسجي فاتح
BACKGROUND, CARD, BORDER = "#faf5fd", "#ffffff", "#e6d8f5"
TEXT, MUTED, TITLE = "#33214f", "#73648f", "#52348f"
PURPLE, PINK, LAVENDER, ROSE = "#7c5ac9", "#d9538f", "#9b72cf", "#e878ad"
HEADER, STRIPE, RED = "#e3d7f9", "#fcf0f7", "#d6457f"
FONT = "Segoe UI"

HEADERS = {"problem": "Problem", "source": "Source", "experiment": "Experiment", "size": "Size",
           "sequential": "Sequential (s)", "multicore": "Multi-core (s)",
           "distributed": "Distributed (s)", "fastest": "Fastest", "best_speedup": "Best speedup",
           "best_mode": "Best parallel", "best_workers": "Workers", "mode": "Mode",
           "workers": "Workers", "chunk_size": "Chunk size", "time_s": "Time (s)",
           "reps": "Repeats", "item": "Item", "value": "Value"}



def real_results(results):
    
    data, comparison = results["data"], results["comparison"]
    return (data[data["problem"] != "Demo workload"],
            comparison[comparison["problem"] != "Demo workload"])


def key_numbers(results):
   
    data, comparison = real_results(results)
    best = comparison.loc[comparison["best_speedup"].idxmax()]
    wins = comparison["fastest"].value_counts()
    return [("Algorithms covered", str(data["problem"].nunique()), "K-Means, Graph, Monte Carlo", PURPLE),
            ("Measurements", f"{len(data):,}", "timing results collected", PINK),
            ("Best speedup", f"{best['best_speedup']:.2f}x",
             f"{best['problem']} - {best['best_mode']}, {best['best_workers']} workers", LAVENDER),
            ("Most often fastest", wins.index[0].title(),
             f"in {wins.iloc[0]} of {len(comparison)} comparisons", ROSE)]


def speedup_overview(results):
   
    _, comparison = real_results(results)
    best = comparison.groupby("problem")["best_speedup"].max().sort_values()
    figure = Figure(figsize=(9, 3.6), layout="constrained")
    ax = figure.subplots()
    bars = ax.barh(list(best.index), best.values,
                   color=[PURPLE if v > 1 else ROSE for v in best.values], height=0.6)
    ax.bar_label(bars, labels=[f"{v:.2f}x" for v in best.values], padding=4, fontsize=9)
    ax.axvline(1, color=RED, linestyle="--", linewidth=1)
    ax.set_xlim(0, max(best.max(), 1) * 1.15)
    ax.set_title("Best speedup per problem (right of the red line = faster than sequential)",
                 fontsize=11, color=TEXT)
    ax.spines[["top", "right"]].set_visible(False)
    return figure



def table_pages(pdf, table, title, rows_per_page=28):
    table = table.astype(object).where(table.notna(), "-")
    for start in range(0, len(table), rows_per_page):
        part = table.iloc[start:start + rows_per_page]
        figure = Figure(figsize=(11.7, 8.3))
        ax = figure.subplots()
        ax.axis("off")
        ax.set_title(title, fontsize=14, color=TITLE, pad=12)
        drawn = ax.table(cellText=part.astype(str).values,
                         colLabels=[HEADERS.get(c, c) for c in part.columns],
                         loc="upper center", cellLoc="center")
        drawn.auto_set_font_size(False)
        drawn.set_fontsize(8)
        drawn.auto_set_column_width(list(range(len(part.columns))))
        drawn.scale(1, 1.35)
        for (row, _), cell in drawn.get_celld().items():
            cell.set_edgecolor(BORDER)
            if row == 0:
                cell.set_facecolor(HEADER)
                cell.set_text_props(color=TITLE, fontweight="bold")
            elif row % 2 == 0:
                cell.set_facecolor(BACKGROUND)
        pdf.savefig(figure)


def build_pdf(results, path):
    with PdfPages(path) as pdf:
        cover = Figure(figsize=(11.7, 8.3))
        cover.text(0.08, 0.86, "Performance Report", fontsize=30, fontweight="bold", color=TITLE)
        cover.text(0.08, 0.81, "Sequential vs Multi-core vs Distributed", fontsize=15, color=MUTED)
        cover.text(0.08, 0.77, f"Generated {datetime.now():%Y-%m-%d %H:%M}", fontsize=10, color=MUTED)
        for i, (title, value, note, color) in enumerate(key_numbers(results)):
            y = 0.64 - i * 0.12
            cover.text(0.08, y + 0.035, title, fontsize=12, color=MUTED)
            cover.text(0.08, y - 0.02, value, fontsize=24, fontweight="bold", color=color)
            cover.text(0.40, y - 0.015, note, fontsize=11, color=TEXT)
        cover.text(0.08, 0.10, "Timings were collected on different machines for different problems: "
                               "compare modes within one problem and source only.",
                   fontsize=9, color=MUTED)
        pdf.savefig(cover)
        pdf.savefig(speedup_overview(results))
        _, comparison = real_results(results)
        table_pages(pdf, comparison, "Comparison of the execution modes")
        for name, draw in results["charts"].items():
            if "Demo workload" not in name:
                pdf.savefig(draw())
        table_pages(pdf, results["failure"], "Failure experiment")



def card(parent, **options):
    return tk.Frame(parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1, **options)


def label(parent, text, size=10, color=TEXT, bold=False, bg=CARD, **options):
    style = (FONT, size, "bold") if bold else (FONT, size)
    return tk.Label(parent, text=text, font=style, fg=color, bg=bg, **options)


def button(parent, text, command, color=PURPLE):
    return tk.Button(parent, text=text, command=command, bg=color, fg="white", relief="flat",
                     activebackground=LAVENDER, activeforeground="white", cursor="hand2",
                     font=(FONT, 10, "bold"), padx=14, pady=6, borderwidth=0)


def setup_style():
    style = ttk.Style()
    style.theme_use("clam")
    height = tkfont.Font(family=FONT, size=10).metrics("linespace") + 10
    style.configure("Treeview", font=(FONT, 10), rowheight=height, background=CARD,
                    fieldbackground=CARD, foreground=TEXT, borderwidth=0)
    style.configure("Treeview.Heading", font=(FONT, 10, "bold"), background=HEADER,
                    foreground=TITLE, relief="flat", padding=6)
    style.map("Treeview.Heading", background=[("active", SIDEBAR_HOVER)])
    style.map("Treeview", background=[("selected", PURPLE)], foreground=[("selected", "white")])
    style.configure("TCombobox", padding=6)


def make_table(parent, table):
    
    frame = card(parent)
    columns = [str(c) for c in table.columns]
    tree = ttk.Treeview(frame, columns=columns, show="headings")
    for column in columns:
        tree.heading(column, text=HEADERS.get(column, column))
        tree.column(column, width=110, minwidth=80, anchor="center")
    rows = table.astype(object).where(table.notna(), "-").itertuples(index=False)
    for i, row in enumerate(rows):
        tree.insert("", "end", values=list(row), tags=("odd" if i % 2 else "even",))
    tree.tag_configure("odd", background=STRIPE)
    y = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
    x = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
    tree.configure(yscrollcommand=y.set, xscrollcommand=x.set)
    tree.grid(row=0, column=0, sticky="nsew")
    y.grid(row=0, column=1, sticky="ns")
    x.grid(row=1, column=0, sticky="ew")
    frame.rowconfigure(0, weight=1)
    frame.columnconfigure(0, weight=1)
    return frame


def show_figure(parent, figure, toolbar=True):
    canvas = FigureCanvasTkAgg(figure, master=parent)
    if toolbar:
        bar = NavigationToolbar2Tk(canvas, parent, pack_toolbar=False)
        bar.pack(side="bottom", fill="x")
    canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)
    canvas.draw()


def export_csv(table, name):
    path = filedialog.asksaveasfilename(defaultextension=".csv", initialfile=name,
                                        filetypes=[("CSV", "*.csv")])
    if path:
        table.to_csv(path, index=False)
        messagebox.showinfo("Export", f"Saved:\n{path}")



class Dashboard(tk.Frame):
   

    PAGES = ["Overview", "Charts", "Comparison", "All results", "Fault tolerance"]

    def __init__(self, parent):
        super().__init__(parent, bg=BACKGROUND)
        setup_style()
        self.results = None
        self.current = "Overview"

        side = tk.Frame(self, bg=SIDEBAR, width=230)
        side.pack(side="left", fill="y")
        label(side, "Performance\nDashboard", 17, TITLE, True, SIDEBAR,
              justify="left").pack(anchor="w", padx=22, pady=(26, 4))
        label(side, "Distributed Processing", 9, MUTED, bg=SIDEBAR).pack(anchor="w", padx=22,
                                                                          pady=(0, 24))
        self.menu = {}
        for name in self.PAGES:
            item = tk.Button(side, text=name, anchor="w", relief="flat", borderwidth=0,
                             font=(FONT, 11), bg=SIDEBAR, fg=TEXT, cursor="hand2",
                             activebackground=SIDEBAR_HOVER, activeforeground=TITLE,
                             padx=22, pady=10, width=20,
                             command=lambda n=name: self.show(n))
            item.pack(fill="x")
            self.menu[name] = item
        button(side, "Export PDF report", self.export_pdf, PINK).pack(side="bottom", fill="x",
                                                                      padx=18, pady=(6, 20))
        button(side, "Reload results", self.reload, PURPLE).pack(side="bottom", fill="x",
                                                                    padx=18)

        self.page = tk.Frame(self, bg=BACKGROUND)
        self.page.pack(side="left", fill="both", expand=True, padx=24, pady=18)
        self.reload()

    def reload(self):
        try:
            self.results = load_all()
        except Exception as error:         
            messagebox.showerror("Could not load results", str(error))
            return
        self.show(self.current)

    def show(self, name):
        if self.results is None:
            return
        self.current = name
        for key, item in self.menu.items():
            item.configure(bg=PURPLE if key == name else SIDEBAR,
                           fg="white" if key == name else TEXT)
        for widget in self.page.winfo_children():
            widget.destroy()
        {"Overview": self.overview_page, "Charts": self.charts_page,
         "Comparison": lambda: self.table_page("Comparison of the execution modes",
                                               self.results["comparison"], "comparison.csv"),
         "All results": lambda: self.table_page("All measurements", self.results["data"],
                                                "all_results.csv"),
         "Fault tolerance": self.failure_page}[name]()

    def title(self, text, subtitle):
        label(self.page, text, 18, TEXT, True, BACKGROUND).pack(anchor="w")
        label(self.page, subtitle, 10, MUTED, bg=BACKGROUND).pack(anchor="w", pady=(0, 12))

    def overview_page(self):
        self.title("Overview", "Sequential vs Multi-core vs Distributed")
        row = tk.Frame(self.page, bg=BACKGROUND)
        row.pack(fill="x")
        for i, (name, value, note, color) in enumerate(key_numbers(self.results)):
            box = card(row)
            box.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 12, 0))
            row.columnconfigure(i, weight=1, uniform="cards")
            tk.Frame(box, bg=color, height=5).pack(fill="x")
            label(box, name, 10, MUTED).pack(anchor="w", padx=14, pady=(10, 0))
            label(box, value, 22, color, True).pack(anchor="w", padx=14)
            label(box, note, 9, MUTED, wraplength=200, justify="left").pack(anchor="w", padx=14,
                                                                            pady=(0, 12))
        chart = card(self.page)
        chart.pack(fill="both", expand=True, pady=(14, 0))
        show_figure(chart, speedup_overview(self.results), toolbar=False)

    def charts_page(self):
        self.title("Charts", "Choose a chart. The toolbar under it can zoom and save the image.")
        names = list(self.results["charts"])
        choice = ttk.Combobox(self.page, values=names, state="readonly", width=70, font=(FONT, 10))
        choice.pack(anchor="w", pady=(0, 10))
        area = card(self.page)
        area.pack(fill="both", expand=True)

        def draw(event=None):
            for widget in area.winfo_children():
                widget.destroy()
            try:
                show_figure(area, self.results["charts"][choice.get()]())
            except Exception as error:
                label(area, f"Cannot draw this chart: {error}", color=RED).pack(pady=20)

        choice.bind("<<ComboboxSelected>>", draw)
        if names:
            choice.current(0)
            draw()

    def table_page(self, title, table, filename):
        self.title(title, f"{len(table)} rows. Times are in seconds.")
        button(self.page, "Export CSV", lambda: export_csv(table, filename)).pack(anchor="w",
                                                                                  pady=(0, 10))
        make_table(self.page, table).pack(fill="both", expand=True)

    def failure_page(self):
        self.title("Fault tolerance", "One Dask worker is stopped while the computation is running.")
        table = self.results["failure"]
        button(self.page, "Export CSV",
               lambda: export_csv(table, "failure_summary.csv")).pack(anchor="w", pady=(0, 10))
        make_table(self.page, table).pack(fill="both", expand=True)

    def export_pdf(self):
        if self.results is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=".pdf", filetypes=[("PDF", "*.pdf")],
                                            initialfile="performance_report.pdf")
        if not path:
            return
        self.configure(cursor="watch")
        self.update_idletasks()
        try:
            build_pdf(self.results, path)
            messagebox.showinfo("PDF report", f"Saved:\n{path}")
        except Exception as error:         
            messagebox.showerror("PDF report", str(error))
        finally:
            self.configure(cursor="")


def main():
    try:                                     
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = tk.Tk()
    root.title("Performance Results Dashboard")
    width = min(1300, root.winfo_screenwidth() - 60)
    height = min(820, root.winfo_screenheight() - 100)
    root.geometry(f"{width}x{height}+20+20")
    Dashboard(root).pack(fill="both", expand=True)
    root.mainloop()


if __name__ == "__main__":
    main()
