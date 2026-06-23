"""
Comparison page — run all methods on a dataset and compare side-by-side.
"""

import tkinter as tk
from tkinter import ttk
import threading

from gui.theme import Colors, Fonts
from gui.widgets.card import MetricCard
from gui.widgets.plot_canvas import PlotCanvas, style_axis
from gui.widgets.progress_bar import StatusBar
from core.datasets import get_dataset_names
from core.stackelberg import StackelbergGame
from core.baselines import grid_search, random_search, bayesian_search
from core.utils import save_results


class ComparisonPage(tk.Frame):
    def __init__(self, parent, app_ref, **kwargs):
        super().__init__(parent, bg=Colors.BG_DARK, **kwargs)
        self.app_ref = app_ref
        self.all_results = {}
        self._build_ui()

    def _build_ui(self):
        canvas = tk.Canvas(self, bg=Colors.BG_DARK, highlightthickness=0)
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=canvas.yview)
        self.scroll_frame = tk.Frame(canvas, bg=Colors.BG_DARK)
        self.scroll_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        header = tk.Frame(self.scroll_frame, bg=Colors.BG_DARK, padx=30, pady=20)
        header.pack(fill="x")
        tk.Label(header, text="📊  Compare All Methods", font=Fonts.TITLE, fg=Colors.TEXT_PRIMARY, bg=Colors.BG_DARK).pack(anchor="w")
        tk.Label(header, text="Run Stackelberg, Grid, Random, and Bayesian search — then compare", font=Fonts.SMALL, fg=Colors.TEXT_SECONDARY, bg=Colors.BG_DARK).pack(anchor="w", pady=(4,0))

        config = tk.LabelFrame(self.scroll_frame, text="  Configuration  ", bg=Colors.BG_CARD, fg=Colors.HIGHLIGHT, font=Fonts.HEADING, padx=20, pady=15, bd=1, relief="solid", highlightbackground=Colors.BORDER, highlightthickness=1)
        config.pack(fill="x", padx=30, pady=10)

        # Row 1: Dataset
        row = tk.Frame(config, bg=Colors.BG_CARD); row.pack(fill="x", pady=5)
        tk.Label(row, text="Dataset:", font=Fonts.BODY_BOLD, fg=Colors.TEXT_PRIMARY, bg=Colors.BG_CARD).pack(side="left", padx=(0,10))
        self.dataset_var = tk.StringVar(value="Iris")
        ttk.Combobox(row, textvariable=self.dataset_var, values=get_dataset_names(), state="readonly", width=18).pack(side="left")

        # Row 2: Learning Rates
        row2 = tk.Frame(config, bg=Colors.BG_CARD); row2.pack(fill="x", pady=5)
        tk.Label(row2, text="Learning Rates:", font=Fonts.BODY_BOLD, fg=Colors.TEXT_PRIMARY, bg=Colors.BG_CARD).pack(side="left", padx=(0,10))
        self.lr_var = tk.StringVar(value="0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001")
        tk.Entry(row2, textvariable=self.lr_var, width=50, font=Fonts.BODY, bg=Colors.BG_INPUT, fg=Colors.TEXT_PRIMARY, insertbackground=Colors.TEXT_PRIMARY, relief="flat", bd=5).pack(side="left")

        # Row 3: Batch Sizes
        row3 = tk.Frame(config, bg=Colors.BG_CARD); row3.pack(fill="x", pady=5)
        tk.Label(row3, text="Batch Sizes:", font=Fonts.BODY_BOLD, fg=Colors.TEXT_PRIMARY, bg=Colors.BG_CARD).pack(side="left", padx=(0,10))
        self.bs_var = tk.StringVar(value="8, 16, 32, 64, 128, 256, 512, 1024")
        tk.Entry(row3, textvariable=self.bs_var, width=50, font=Fonts.BODY, bg=Colors.BG_INPUT, fg=Colors.TEXT_PRIMARY, insertbackground=Colors.TEXT_PRIMARY, relief="flat", bd=5).pack(side="left")

        # Row 4: Dropout Rates
        row4 = tk.Frame(config, bg=Colors.BG_CARD); row4.pack(fill="x", pady=5)
        tk.Label(row4, text="Dropout Rates:", font=Fonts.BODY_BOLD, fg=Colors.TEXT_PRIMARY, bg=Colors.BG_CARD).pack(side="left", padx=(0,10))
        self.dropout_var = tk.StringVar(value="0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7")
        tk.Entry(row4, textvariable=self.dropout_var, width=50, font=Fonts.BODY, bg=Colors.BG_INPUT, fg=Colors.TEXT_PRIMARY, insertbackground=Colors.TEXT_PRIMARY, relief="flat", bd=5).pack(side="left")

        # Row 5: Epochs
        row5 = tk.Frame(config, bg=Colors.BG_CARD); row5.pack(fill="x", pady=5)
        tk.Label(row5, text="Epochs:", font=Fonts.BODY_BOLD, fg=Colors.TEXT_PRIMARY, bg=Colors.BG_CARD).pack(side="left", padx=(0,10))
        self.epochs_var = tk.IntVar(value=50)
        ttk.Spinbox(row5, from_=1, to=1000, textvariable=self.epochs_var, width=10, font=Fonts.BODY).pack(side="left")

        # Row 6: Trials
        row6 = tk.Frame(config, bg=Colors.BG_CARD); row6.pack(fill="x", pady=5)
        tk.Label(row6, text="Trials (Random/Bayesian):", font=Fonts.BODY_BOLD, fg=Colors.TEXT_PRIMARY, bg=Colors.BG_CARD).pack(side="left", padx=(0,10))
        self.trials_var = tk.IntVar(value=9)
        tk.Spinbox(row6, from_=1, to=200, increment=5, textvariable=self.trials_var, width=6, font=Fonts.BODY, bg=Colors.BG_INPUT, fg=Colors.TEXT_PRIMARY, insertbackground=Colors.TEXT_PRIMARY).pack(side="left")

        btn_frame = tk.Frame(config, bg=Colors.BG_CARD); btn_frame.pack(fill="x", pady=(15,5))
        self.run_btn = ttk.Button(btn_frame, text="▶  Run All Methods", style="Accent.TButton", command=self._run_all)
        self.run_btn.pack(side="left")
        self.save_btn = ttk.Button(btn_frame, text="💾  Save All Results", style="Success.TButton", command=self._save_all, state="disabled")
        self.save_btn.pack(side="left", padx=(15,0))

        self.status_bar = StatusBar(self.scroll_frame); self.status_bar.pack(fill="x", padx=30, pady=5)

        res = tk.Frame(self.scroll_frame, bg=Colors.BG_DARK, padx=30); res.pack(fill="x", pady=10)

        # Comparison table
        tk.Label(res, text="Method Comparison", font=Fonts.HEADING, fg=Colors.TEXT_PRIMARY, bg=Colors.BG_DARK).pack(anchor="w", pady=(10,5))
        tf = tk.Frame(res, bg=Colors.BG_DARK); tf.pack(fill="x", pady=5)
        cols = ("method","best_lr","best_bs","best_do","val_acc","test_acc","test_f1","trials","time")
        self.tree = ttk.Treeview(tf, columns=cols, show="headings", height=5)
        headings = ["Method","Best LR","Best BS","Best Dropout","Val Acc","Test Acc","Test F1","Trials","Time (s)"]
        for c, h in zip(cols, headings):
            self.tree.heading(c, text=h); self.tree.column(c, width=115, anchor="center")
        self.tree.column("method", width=150, anchor="w")
        self.tree.pack(fill="x", expand=True)

        # Plots
        plots = tk.Frame(res, bg=Colors.BG_DARK); plots.pack(fill="x", pady=10)
        self.acc_canvas = PlotCanvas(plots, figsize=(5,3.5))
        self.acc_canvas.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")
        self.eff_canvas = PlotCanvas(plots, figsize=(5,3.5))
        self.eff_canvas.grid(row=0, column=1, padx=5, pady=5, sticky="nsew")
        plots.columnconfigure(0, weight=1); plots.columnconfigure(1, weight=1)



        tk.Frame(self.scroll_frame, bg=Colors.BG_DARK, height=30).pack()

    def _parse_list(self, text, cast=float):
        try:
            return [cast(x.strip()) for x in text.split(",") if x.strip()]
        except ValueError:
            return None

    def _run_all(self):
        lrs = self._parse_list(self.lr_var.get(), float)
        bss = self._parse_list(self.bs_var.get(), int)
        dos = self._parse_list(self.dropout_var.get(), float)
        try:
            epochs_val = int(self.epochs_var.get())
        except ValueError:
            epochs_val = None
        nt = self.trials_var.get()

        if not lrs or not bss or not dos or epochs_val is None:
            self.status_bar.set_progress(0, "Error: Invalid learning rates, batch sizes, dropouts or epochs")
            return

        self.run_btn.configure(state="disabled"); self.save_btn.configure(state="disabled"); self.status_bar.reset()
        self.all_results = {}

        def callback(step, total, message, details=None):
            pass

        def update_status(pct, msg):
            self.after(0, lambda: self.status_bar.set_progress(pct, msg))

        def run():
            try:
                ds = self.dataset_var.get()

                update_status(5, "Running Stackelberg Game...")
                game = StackelbergGame(ds, learning_rates=lrs, batch_sizes=bss, dropouts=dos, epochs=epochs_val, callback=callback)
                self.all_results["Stackelberg"] = game.run()

                update_status(30, "Running Grid Search...")
                self.all_results["Grid Search"] = grid_search(ds, learning_rates=lrs, batch_sizes=bss, dropouts=dos, epochs=epochs_val)

                update_status(55, "Running Random Search...")
                self.all_results["Random Search"] = random_search(ds, learning_rates=lrs, batch_sizes=bss, dropouts=dos, epochs=epochs_val, n_trials=nt)

                update_status(80, "Running Bayesian (Optuna)...")
                self.all_results["Bayesian (Optuna)"] = bayesian_search(ds, learning_rates=lrs, batch_sizes=bss, dropouts=dos, epochs=epochs_val, n_trials=nt)

                if hasattr(self.app_ref, 'latest_results'):
                    self.app_ref.latest_results.update(self.all_results)

                self.after(0, lambda: self._display_comparison())
            except Exception as e:
                update_status(0, f"Error: {e}")
            finally:
                self.after(0, lambda: self.run_btn.configure(state="normal"))

        threading.Thread(target=run, daemon=True).start()

    def _display_comparison(self):
        for item in self.tree.get_children(): self.tree.delete(item)

        methods = []; accs = []; test_accs = []; times = []; trials_list = []
        for name, r in self.all_results.items():
            tr = r.get("test_results", {})
            self.tree.insert("", "end", values=(
                name, f"{r['best_lr']}", f"{r['best_batch_size']}",
                f"{r.get('best_dropout', 0.3):.2f}",
                f"{r['best_val_accuracy']:.4f}", f"{tr.get('accuracy',0):.4f}",
                f"{tr.get('f1',0):.4f}", f"{r['total_trials']}", f"{r['total_time']:.2f}"
            ))
            methods.append(name); accs.append(r['best_val_accuracy'])
            test_accs.append(tr.get('accuracy',0)); times.append(r['total_time'])
            trials_list.append(r['total_trials'])

        colors = [Colors.HIGHLIGHT, Colors.INFO, Colors.WARNING, Colors.SUCCESS]

        # Accuracy bar chart
        self.acc_canvas.clear(); ax = self.acc_canvas.add_subplot(111)
        bars = ax.bar(range(len(methods)), test_accs, color=colors[:len(methods)], alpha=0.85)
        ax.set_xticks(range(len(methods))); ax.set_xticklabels(methods, fontsize=8, rotation=15)
        ax.set_ylabel("Test Accuracy"); ax.set_title("Test Accuracy Comparison")
        ax.set_ylim(min(test_accs)*0.9 if test_accs else 0, 1.05)
        for bar, val in zip(bars, test_accs):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005, f"{val:.3f}", ha="center", fontsize=9, color=Colors.TEXT_PRIMARY)
        self.acc_canvas.draw()

        # Efficiency: trials vs time
        self.eff_canvas.clear(); ax2 = self.eff_canvas.add_subplot(111)
        x = range(len(methods))
        w = 0.35
        b1 = ax2.bar([i-w/2 for i in x], trials_list, w, color=Colors.HIGHLIGHT, alpha=0.85, label="Trials")
        ax2_twin = ax2.twinx()
        b2 = ax2_twin.bar([i+w/2 for i in x], times, w, color=Colors.INFO, alpha=0.85, label="Time (s)")
        ax2.set_xticks(list(x)); ax2.set_xticklabels(methods, fontsize=8, rotation=15)
        ax2.set_ylabel("Trials"); ax2_twin.set_ylabel("Time (s)"); ax2.set_title("Efficiency Comparison")
        style_axis(ax2_twin)
        ax2.legend(loc="upper left", fontsize=8, facecolor=Colors.BG_CARD, edgecolor=Colors.BORDER, labelcolor=Colors.TEXT_PRIMARY)
        ax2_twin.legend(loc="upper right", fontsize=8, facecolor=Colors.BG_CARD, edgecolor=Colors.BORDER, labelcolor=Colors.TEXT_PRIMARY)
        self.eff_canvas.draw()



        self.save_btn.configure(state="normal")
        self.status_bar.set_progress(100, "All methods complete! Comparison ready.")

    def _save_all(self):
        for name, r in self.all_results.items():
            save_results(r)
        self.status_bar.set_progress(100, f"Saved {len(self.all_results)} result files!")
