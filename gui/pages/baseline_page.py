"""
Baseline Methods page — Grid Search, Random Search, Bayesian Optimisation.
"""

import tkinter as tk
from tkinter import ttk
import threading

from gui.theme import Colors, Fonts
from gui.widgets.card import MetricCard
from gui.widgets.plot_canvas import PlotCanvas, style_axis
from gui.widgets.progress_bar import StatusBar
from core.datasets import get_dataset_names
from core.baselines import grid_search, random_search, bayesian_search
from core.utils import save_model, save_results


class BaselinePage(tk.Frame):
    def __init__(self, parent, app_ref, **kwargs):
        super().__init__(parent, bg=Colors.BG_DARK, **kwargs)
        self.app_ref = app_ref
        self.current_results = None
        self.current_model = None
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
        tk.Label(header, text="🔍  Baseline Methods", font=Fonts.TITLE, fg=Colors.TEXT_PRIMARY, bg=Colors.BG_DARK).pack(anchor="w")
        tk.Label(header, text="Compare Grid Search, Random Search, and Bayesian Optimisation", font=Fonts.SMALL, fg=Colors.TEXT_SECONDARY, bg=Colors.BG_DARK).pack(anchor="w", pady=(4,0))

        config_frame = tk.LabelFrame(self.scroll_frame, text="  Configuration  ", bg=Colors.BG_CARD, fg=Colors.HIGHLIGHT, font=Fonts.HEADING, padx=20, pady=15, bd=1, relief="solid", highlightbackground=Colors.BORDER, highlightthickness=1)
        config_frame.pack(fill="x", padx=30, pady=10)

        # Row 1: Dataset and Method
        row1 = tk.Frame(config_frame, bg=Colors.BG_CARD); row1.pack(fill="x", pady=5)
        tk.Label(row1, text="Dataset:", font=Fonts.BODY_BOLD, fg=Colors.TEXT_PRIMARY, bg=Colors.BG_CARD).pack(side="left", padx=(0,10))
        self.dataset_var = tk.StringVar(value="Iris")
        ttk.Combobox(row1, textvariable=self.dataset_var, values=get_dataset_names(), state="readonly", width=18).pack(side="left", padx=(0,30))
        tk.Label(row1, text="Method:", font=Fonts.BODY_BOLD, fg=Colors.TEXT_PRIMARY, bg=Colors.BG_CARD).pack(side="left", padx=(0,10))
        self.method_var = tk.StringVar(value="Grid Search")
        ttk.Combobox(row1, textvariable=self.method_var, values=["Grid Search","Random Search","Bayesian (Optuna)"], state="readonly", width=20).pack(side="left")

        # Row 2: Learning Rates
        row2 = tk.Frame(config_frame, bg=Colors.BG_CARD); row2.pack(fill="x", pady=5)
        tk.Label(row2, text="Learning Rates:", font=Fonts.BODY_BOLD, fg=Colors.TEXT_PRIMARY, bg=Colors.BG_CARD).pack(side="left", padx=(0,10))
        self.lr_var = tk.StringVar(value="0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001")
        tk.Entry(row2, textvariable=self.lr_var, width=50, font=Fonts.BODY, bg=Colors.BG_INPUT, fg=Colors.TEXT_PRIMARY, insertbackground=Colors.TEXT_PRIMARY, relief="flat", bd=5).pack(side="left")

        # Row 3: Batch Sizes
        row3 = tk.Frame(config_frame, bg=Colors.BG_CARD); row3.pack(fill="x", pady=5)
        tk.Label(row3, text="Batch Sizes:", font=Fonts.BODY_BOLD, fg=Colors.TEXT_PRIMARY, bg=Colors.BG_CARD).pack(side="left", padx=(0,10))
        self.bs_var = tk.StringVar(value="8, 16, 32, 64, 128, 256, 512, 1024")
        tk.Entry(row3, textvariable=self.bs_var, width=50, font=Fonts.BODY, bg=Colors.BG_INPUT, fg=Colors.TEXT_PRIMARY, insertbackground=Colors.TEXT_PRIMARY, relief="flat", bd=5).pack(side="left")

        # Row 4: Dropout Rates
        row4 = tk.Frame(config_frame, bg=Colors.BG_CARD); row4.pack(fill="x", pady=5)
        tk.Label(row4, text="Dropout Rates:", font=Fonts.BODY_BOLD, fg=Colors.TEXT_PRIMARY, bg=Colors.BG_CARD).pack(side="left", padx=(0,10))
        self.dropout_var = tk.StringVar(value="0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7")
        tk.Entry(row4, textvariable=self.dropout_var, width=50, font=Fonts.BODY, bg=Colors.BG_INPUT, fg=Colors.TEXT_PRIMARY, insertbackground=Colors.TEXT_PRIMARY, relief="flat", bd=5).pack(side="left")

        # Row 5: Epochs
        row5 = tk.Frame(config_frame, bg=Colors.BG_CARD); row5.pack(fill="x", pady=5)
        tk.Label(row5, text="Epochs:", font=Fonts.BODY_BOLD, fg=Colors.TEXT_PRIMARY, bg=Colors.BG_CARD).pack(side="left", padx=(0,10))
        self.epochs_var = tk.IntVar(value=50)
        ttk.Spinbox(row5, from_=1, to=1000, textvariable=self.epochs_var, width=10, font=Fonts.BODY).pack(side="left")

        # Row 6: Trials
        row6 = tk.Frame(config_frame, bg=Colors.BG_CARD); row6.pack(fill="x", pady=5)
        tk.Label(row6, text="Trials (Random/Bayesian):", font=Fonts.BODY_BOLD, fg=Colors.TEXT_PRIMARY, bg=Colors.BG_CARD).pack(side="left", padx=(0,10))
        self.trials_var = tk.IntVar(value=9)
        tk.Spinbox(row6, from_=1, to=200, increment=5, textvariable=self.trials_var, width=6, font=Fonts.BODY, bg=Colors.BG_INPUT, fg=Colors.TEXT_PRIMARY, insertbackground=Colors.TEXT_PRIMARY).pack(side="left")

        btn_frame = tk.Frame(config_frame, bg=Colors.BG_CARD); btn_frame.pack(fill="x", pady=(15,5))
        self.run_btn = ttk.Button(btn_frame, text="▶  Run Baseline", style="Accent.TButton", command=self._run_baseline)
        self.run_btn.pack(side="left")
        self.save_btn = ttk.Button(btn_frame, text="💾  Save", style="Success.TButton", command=self._save, state="disabled")
        self.save_btn.pack(side="left", padx=(15,0))

        self.status_bar = StatusBar(self.scroll_frame); self.status_bar.pack(fill="x", padx=30, pady=5)

        results_frame = tk.Frame(self.scroll_frame, bg=Colors.BG_DARK, padx=30); results_frame.pack(fill="x", pady=10)
        cards = tk.Frame(results_frame, bg=Colors.BG_DARK); cards.pack(fill="x", pady=10)
        self.card_method = MetricCard(cards, title="Method", value="—", color=Colors.INFO)
        self.card_method.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")
        self.card_accuracy = MetricCard(cards, title="Best Val Accuracy", value="—", color=Colors.SUCCESS)
        self.card_accuracy.grid(row=0, column=1, padx=5, pady=5, sticky="nsew")
        self.card_lr = MetricCard(cards, title="Best LR", value="—", color=Colors.INFO)
        self.card_lr.grid(row=0, column=2, padx=5, pady=5, sticky="nsew")
        self.card_bs = MetricCard(cards, title="Best Batch Size", value="—", color=Colors.WARNING)
        self.card_bs.grid(row=0, column=3, padx=5, pady=5, sticky="nsew")
        self.card_do = MetricCard(cards, title="Best Dropout", value="—", color=Colors.INFO)
        self.card_do.grid(row=0, column=4, padx=5, pady=5, sticky="nsew")
        self.card_trials = MetricCard(cards, title="Trials Used", value="—", color=Colors.HIGHLIGHT)
        self.card_trials.grid(row=0, column=5, padx=5, pady=5, sticky="nsew")
        for i in range(6): cards.columnconfigure(i, weight=1)

        plots_frame = tk.Frame(results_frame, bg=Colors.BG_DARK); plots_frame.pack(fill="x", pady=10)
        self.trials_canvas = PlotCanvas(plots_frame, figsize=(5,3.5))
        self.trials_canvas.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")
        self.curves_canvas = PlotCanvas(plots_frame, figsize=(5,3.5))
        self.curves_canvas.grid(row=0, column=1, padx=5, pady=5, sticky="nsew")
        plots_frame.columnconfigure(0, weight=1); plots_frame.columnconfigure(1, weight=1)

        tk.Label(results_frame, text="Trial Results", font=Fonts.HEADING, fg=Colors.TEXT_PRIMARY, bg=Colors.BG_DARK).pack(anchor="w", pady=(10,5))
        tree_frame = tk.Frame(results_frame, bg=Colors.BG_DARK); tree_frame.pack(fill="x", pady=5)
        columns = ("trial","lr","batch_size","dropout","val_loss","val_accuracy","time")
        self.tree = ttk.Treeview(tree_frame, columns=columns, show="headings", height=10)
        for c, t in zip(columns, ["#","Learning Rate","Batch Size","Dropout","Val Loss","Val Accuracy","Time (s)"]):
            self.tree.heading(c, text=t); self.tree.column(c, width=105, anchor="center")
        self.tree.column("trial", width=50)
        self.tree.pack(side="left", fill="x", expand=True)
        tk.Frame(self.scroll_frame, bg=Colors.BG_DARK, height=30).pack()

    def _parse_list(self, text, cast=float):
        try:
            return [cast(x.strip()) for x in text.split(",") if x.strip()]
        except ValueError:
            return None

    def _run_baseline(self):
        method = self.method_var.get()
        lrs = self._parse_list(self.lr_var.get(), float)
        bss = self._parse_list(self.bs_var.get(), int)
        dos = self._parse_list(self.dropout_var.get(), float)
        try:
            epochs_val = int(self.epochs_var.get())
        except ValueError:
            epochs_val = None

        if not lrs or not bss or not dos or epochs_val is None:
            self.status_bar.set_progress(0, "Error: Invalid learning rates, batch sizes, dropouts or epochs")
            return

        self.run_btn.configure(state="disabled"); self.save_btn.configure(state="disabled"); self.status_bar.reset()
        def callback(step, total, message):
            pct = int((step/total)*100) if total > 0 else 0
            self.after(0, lambda: self.status_bar.set_progress(pct, message))
        def run():
            try:
                ds = self.dataset_var.get(); nt = self.trials_var.get()
                if method == "Grid Search":
                    results = grid_search(ds, learning_rates=lrs, batch_sizes=bss, dropouts=dos, epochs=epochs_val, callback=callback)
                elif method == "Random Search":
                    results = random_search(ds, learning_rates=lrs, batch_sizes=bss, dropouts=dos, epochs=epochs_val, n_trials=nt, callback=callback)
                else:
                    results = bayesian_search(ds, learning_rates=lrs, batch_sizes=bss, dropouts=dos, epochs=epochs_val, n_trials=nt, callback=callback)
                self.current_results = results; self.current_model = results.get("best_model")
                self.after(0, lambda: self._display_results(results))
            except Exception as e:
                self.after(0, lambda: self.status_bar.set_progress(0, f"Error: {e}"))
            finally:
                self.after(0, lambda: self.run_btn.configure(state="normal"))
        threading.Thread(target=run, daemon=True).start()

    def _display_results(self, results):
        self.card_method.update_value(results["method"])
        self.card_accuracy.update_value(f"{results['best_val_accuracy']:.4f}")
        self.card_lr.update_value(f"{results['best_lr']}")
        self.card_bs.update_value(f"{results['best_batch_size']}")
        self.card_do.update_value(f"{results.get('best_dropout', 0.3):.2f}")
        self.card_trials.update_value(f"{results['total_trials']}")
        self.save_btn.configure(state="normal")
        if hasattr(self.app_ref, 'latest_results'): self.app_ref.latest_results[results["method"]] = results

        self.trials_canvas.clear(); ax = self.trials_canvas.add_subplot(111)
        trials = results.get("trials", [])
        if trials:
            accs = [t["best_val_accuracy"] for t in trials]
            ax.bar(range(1, len(trials)+1), accs, color=Colors.CHART_COLORS[:len(trials)], alpha=0.85)
            ax.set_xlabel("Trial"); ax.set_ylabel("Val Accuracy"); ax.set_title(f"{results['method']} — Trials")
            ax.set_xticks(list(range(1, len(trials)+1)))
        self.trials_canvas.draw()

        self.curves_canvas.clear(); ax2 = self.curves_canvas.add_subplot(111)
        history = results.get("spe_history", {})
        if history:
            epochs = range(1, len(history["train_loss"])+1)
            ax2.plot(epochs, history["train_loss"], color=Colors.CHART_COLORS[0], label="Train Loss", linewidth=2)
            ax2.plot(epochs, history["val_loss"], color=Colors.CHART_COLORS[1], label="Val Loss", linewidth=2)
            ax2_twin = ax2.twinx()
            ax2_twin.plot(epochs, history["val_accuracy"], color=Colors.CHART_COLORS[2], label="Val Acc", linewidth=2, linestyle="--")
            ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss"); ax2_twin.set_ylabel("Accuracy")
            ax2.set_title("Best Model — Training Curves"); style_axis(ax2_twin)
            l1, lb1 = ax2.get_legend_handles_labels(); l2, lb2 = ax2_twin.get_legend_handles_labels()
            ax2.legend(l1+l2, lb1+lb2, loc="center right", fontsize=8, facecolor=Colors.BG_CARD, edgecolor=Colors.BORDER, labelcolor=Colors.TEXT_PRIMARY)
        self.curves_canvas.draw()

        for item in self.tree.get_children(): self.tree.delete(item)
        for i, t in enumerate(trials):
            self.tree.insert("", "end", values=(
                f"{i+1}", f"{t['lr']}", f"{t['batch_size']}", f"{t.get('dropout',0.3):.2f}",
                f"{t['best_val_loss']:.4f}", f"{t['best_val_accuracy']:.4f}", f"{t['total_time']:.2f}"
            ))
        self.status_bar.set_progress(100, f"{results['method']} complete!")

    def _save(self):
        if self.current_results and self.current_model:
            mp = save_model(
                self.current_model,
                self.current_results["dataset"],
                self.current_results["method"],
                metadata={
                    "lr": self.current_results["best_lr"],
                    "batch_size": self.current_results["best_batch_size"],
                    "dropout": self.current_results.get("best_dropout", 0.3),
                    "epochs": self.current_results.get("best_epochs", 50),
                    "accuracy": self.current_results["best_val_accuracy"],
                }
            )
            save_results(self.current_results)
            self.status_bar.set_progress(100, f"Saved! Model: {mp.split('/')[-1]}")
