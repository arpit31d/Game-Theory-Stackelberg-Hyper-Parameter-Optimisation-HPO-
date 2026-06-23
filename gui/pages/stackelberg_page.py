"""
Stackelberg Game page — configure and run the Stackelberg hyperparameter game.
"""

import tkinter as tk
from tkinter import ttk
import threading
import numpy as np

from gui.theme import Colors, Fonts
from gui.widgets.card import MetricCard
from gui.widgets.plot_canvas import PlotCanvas, style_axis
from gui.widgets.progress_bar import StatusBar
from core.datasets import get_dataset_names
from core.stackelberg import StackelbergGame
from core.utils import save_model, save_results


class StackelbergPage(tk.Frame):
    """Page for configuring and running the Stackelberg game."""

    def __init__(self, parent, app_ref, **kwargs):
        super().__init__(parent, bg=Colors.BG_DARK, **kwargs)
        self.app_ref = app_ref
        self.current_results = None
        self.current_model = None
        self._build_ui()

    def _build_ui(self):
        # Main container with scrollbar
        canvas = tk.Canvas(self, bg=Colors.BG_DARK, highlightthickness=0)
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=canvas.yview)
        self.scroll_frame = tk.Frame(canvas, bg=Colors.BG_DARK)

        self.scroll_frame.bind(
            "<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.create_window((0, 0), window=self.scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # ── Header ──
        header = tk.Frame(self.scroll_frame, bg=Colors.BG_DARK, padx=30, pady=20)
        header.pack(fill="x")

        tk.Label(
            header, text="🎯  Stackelberg Game",
            font=Fonts.TITLE, fg=Colors.TEXT_PRIMARY, bg=Colors.BG_DARK
        ).pack(anchor="w")

        tk.Label(
            header, text="Configure the game tree and find the Subgame Perfect Equilibrium",
            font=Fonts.SMALL, fg=Colors.TEXT_SECONDARY, bg=Colors.BG_DARK
        ).pack(anchor="w", pady=(4, 0))

        # ── Configuration Section ──
        config_frame = tk.LabelFrame(
            self.scroll_frame, text="  Game Configuration  ",
            bg=Colors.BG_CARD, fg=Colors.HIGHLIGHT, font=Fonts.HEADING,
            padx=20, pady=15, bd=1, relief="solid",
            highlightbackground=Colors.BORDER, highlightthickness=1
        )
        config_frame.pack(fill="x", padx=30, pady=10)

        # Row 1: Dataset
        row1 = tk.Frame(config_frame, bg=Colors.BG_CARD)
        row1.pack(fill="x", pady=5)

        tk.Label(row1, text="Dataset:", font=Fonts.BODY_BOLD, fg=Colors.TEXT_PRIMARY,
                 bg=Colors.BG_CARD).pack(side="left", padx=(0, 10))
        self.dataset_var = tk.StringVar(value="Iris")
        dataset_combo = ttk.Combobox(
            row1, textvariable=self.dataset_var,
            values=get_dataset_names(), state="readonly", width=18
        )
        dataset_combo.pack(side="left")

        # Row 2: Learning Rates
        row2 = tk.Frame(config_frame, bg=Colors.BG_CARD)
        row2.pack(fill="x", pady=5)

        tk.Label(row2, text="Learning Rates:", font=Fonts.BODY_BOLD,
                 fg=Colors.TEXT_PRIMARY, bg=Colors.BG_CARD).pack(side="left", padx=(0, 10))
        self.lr_var = tk.StringVar(value="0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001")
        lr_entry = tk.Entry(
            row2, textvariable=self.lr_var, width=50,
            font=Fonts.BODY, bg=Colors.BG_INPUT, fg=Colors.TEXT_PRIMARY,
            insertbackground=Colors.TEXT_PRIMARY, relief="flat", bd=5
        )
        lr_entry.pack(side="left")

        # Row 3: Batch Sizes
        row3 = tk.Frame(config_frame, bg=Colors.BG_CARD)
        row3.pack(fill="x", pady=5)

        tk.Label(row3, text="Batch Sizes:", font=Fonts.BODY_BOLD,
                 fg=Colors.TEXT_PRIMARY, bg=Colors.BG_CARD).pack(side="left", padx=(0, 10))
        self.bs_var = tk.StringVar(value="8, 16, 32, 64, 128, 256, 512, 1024")
        bs_entry = tk.Entry(
            row3, textvariable=self.bs_var, width=50,
            font=Fonts.BODY, bg=Colors.BG_INPUT, fg=Colors.TEXT_PRIMARY,
            insertbackground=Colors.TEXT_PRIMARY, relief="flat", bd=5
        )
        bs_entry.pack(side="left")

        # Row 4: Dropout Rates
        row4 = tk.Frame(config_frame, bg=Colors.BG_CARD)
        row4.pack(fill="x", pady=5)

        tk.Label(row4, text="Dropout Rates:", font=Fonts.BODY_BOLD,
                 fg=Colors.TEXT_PRIMARY, bg=Colors.BG_CARD).pack(side="left", padx=(0, 10))
        self.dropout_var = tk.StringVar(value="0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7")
        dropout_entry = tk.Entry(
            row4, textvariable=self.dropout_var, width=50,
            font=Fonts.BODY, bg=Colors.BG_INPUT, fg=Colors.TEXT_PRIMARY,
            insertbackground=Colors.TEXT_PRIMARY, relief="flat", bd=5
        )
        dropout_entry.pack(side="left")

        # Row 5: Epochs
        row5 = tk.Frame(config_frame, bg=Colors.BG_CARD)
        row5.pack(fill="x", pady=5)

        tk.Label(row5, text="Epochs:", font=Fonts.BODY_BOLD,
                 fg=Colors.TEXT_PRIMARY, bg=Colors.BG_CARD).pack(side="left", padx=(0, 10))
        self.epochs_var = tk.IntVar(value=50)
        epochs_spinbox = ttk.Spinbox(
            row5, from_=1, to=1000, textvariable=self.epochs_var, width=10,
            font=Fonts.BODY
        )
        epochs_spinbox.pack(side="left")

        # Run Button
        btn_frame = tk.Frame(config_frame, bg=Colors.BG_CARD)
        btn_frame.pack(fill="x", pady=(15, 5))

        self.run_btn = ttk.Button(
            btn_frame, text="▶  Run Stackelberg Game",
            style="Accent.TButton", command=self._run_game
        )
        self.run_btn.pack(side="left")

        self.save_btn = ttk.Button(
            btn_frame, text="💾  Save Model & Results",
            style="Success.TButton", command=self._save,
            state="disabled"
        )
        self.save_btn.pack(side="left", padx=(15, 0))

        # ── Status Bar ──
        self.status_bar = StatusBar(self.scroll_frame)
        self.status_bar.pack(fill="x", padx=30, pady=5)

        # ── Results Section ──
        self.results_frame = tk.Frame(self.scroll_frame, bg=Colors.BG_DARK, padx=30)
        self.results_frame.pack(fill="x", pady=10)

        # ── Metric Cards ──
        self.cards_frame = tk.Frame(self.results_frame, bg=Colors.BG_DARK)
        self.cards_frame.pack(fill="x", pady=10)

        self.card_accuracy = MetricCard(self.cards_frame, title="Best Val Accuracy", value="—", color=Colors.SUCCESS)
        self.card_accuracy.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")

        self.card_lr = MetricCard(self.cards_frame, title="Best Learning Rate", value="—", color=Colors.INFO)
        self.card_lr.grid(row=0, column=1, padx=5, pady=5, sticky="nsew")

        self.card_bs = MetricCard(self.cards_frame, title="Best Batch Size", value="—", color=Colors.WARNING)
        self.card_bs.grid(row=0, column=2, padx=5, pady=5, sticky="nsew")

        self.card_do = MetricCard(self.cards_frame, title="Best Dropout", value="—", color=Colors.INFO)
        self.card_do.grid(row=0, column=3, padx=5, pady=5, sticky="nsew")

        self.card_trials = MetricCard(self.cards_frame, title="Total Trials", value="—", color=Colors.HIGHLIGHT)
        self.card_trials.grid(row=0, column=4, padx=5, pady=5, sticky="nsew")

        for i in range(5):
            self.cards_frame.columnconfigure(i, weight=1)

        # ── Plots ──
        plots_frame = tk.Frame(self.results_frame, bg=Colors.BG_DARK)
        plots_frame.pack(fill="x", pady=10)

        # Payoff Heatmap
        self.heatmap_canvas = PlotCanvas(plots_frame, figsize=(5, 3.5))
        self.heatmap_canvas.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")

        # Training Curves
        self.curves_canvas = PlotCanvas(plots_frame, figsize=(5, 3.5))
        self.curves_canvas.grid(row=0, column=1, padx=5, pady=5, sticky="nsew")

        plots_frame.columnconfigure(0, weight=1)
        plots_frame.columnconfigure(1, weight=1)

        # ── Game Tree Table ──
        table_label = tk.Label(
            self.results_frame, text="Game Tree — All Leader Moves & Payoffs",
            font=Fonts.HEADING, fg=Colors.TEXT_PRIMARY, bg=Colors.BG_DARK
        )
        table_label.pack(anchor="w", pady=(10, 5))

        tree_frame = tk.Frame(self.results_frame, bg=Colors.BG_DARK)
        tree_frame.pack(fill="x", pady=5)

        columns = ("lr", "batch_size", "dropout", "val_loss", "val_accuracy", "time", "is_spe")
        self.tree = ttk.Treeview(tree_frame, columns=columns, show="headings", height=10)
        self.tree.heading("lr", text="Learning Rate")
        self.tree.heading("batch_size", text="Batch Size")
        self.tree.heading("dropout", text="Dropout")
        self.tree.heading("val_loss", text="Best Val Loss")
        self.tree.heading("val_accuracy", text="Best Val Accuracy")
        self.tree.heading("time", text="Time (s)")
        self.tree.heading("is_spe", text="SPE?")

        for col in columns:
            self.tree.column(col, width=105, anchor="center")

        tree_scroll = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=tree_scroll.set)
        self.tree.pack(side="left", fill="x", expand=True)
        tree_scroll.pack(side="right", fill="y")

        # Bottom padding
        tk.Frame(self.scroll_frame, bg=Colors.BG_DARK, height=30).pack()

    def _parse_list(self, text, cast=float):
        """Parse comma-separated values from a text field."""
        try:
            return [cast(x.strip()) for x in text.split(",") if x.strip()]
        except ValueError:
            return None

    def _run_game(self):
        """Start the Stackelberg game in a background thread."""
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

        self.run_btn.configure(state="disabled")
        self.save_btn.configure(state="disabled")
        self.status_bar.reset()

        def callback(step, total, message, details=None):
            if total > 0:
                pct = int((step / total) * 100)
            else:
                pct = 0
            self.after(0, lambda: self.status_bar.set_progress(pct, message))

        def run():
            try:
                game = StackelbergGame(
                    dataset_name=self.dataset_var.get(),
                    learning_rates=lrs,
                    batch_sizes=bss,
                    dropouts=dos,
                    epochs=epochs_val,
                    callback=callback,
                )
                results = game.run()
                self.current_results = results
                self.current_model = game.best_model
                self.after(0, lambda: self._display_results(results, game))
            except Exception as e:
                self.after(0, lambda: self.status_bar.set_progress(0, f"Error: {e}"))
            finally:
                self.after(0, lambda: self.run_btn.configure(state="normal"))

        threading.Thread(target=run, daemon=True).start()

    def _display_results(self, results, game):
        """Update UI with game results."""
        # Update cards
        self.card_accuracy.update_value(f"{results['best_val_accuracy']:.4f}")
        self.card_lr.update_value(f"{results['best_lr']}")
        self.card_bs.update_value(f"{results['best_batch_size']}")
        self.card_do.update_value(f"{results['best_dropout']:.2f}")
        self.card_trials.update_value(f"{results['total_trials']}")

        self.save_btn.configure(state="normal")

        # Store results in app for other pages
        if hasattr(self.app_ref, 'latest_results'):
            self.app_ref.latest_results["Stackelberg"] = results

        # ── Payoff Heatmap ──
        self.heatmap_canvas.clear()
        ax = self.heatmap_canvas.add_subplot(111)
        matrix = game.get_payoff_matrix()
        im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto")
        ax.set_xticks(range(len(game.batch_sizes)))
        ax.set_xticklabels([str(bs) for bs in game.batch_sizes])
        ax.set_yticks(range(len(game.learning_rates)))
        ax.set_yticklabels([str(lr) for lr in game.learning_rates])
        ax.set_xlabel("Batch Size")
        ax.set_ylabel("Learning Rate")
        ax.set_title("Payoff Matrix (Val Accuracy)")

        # Annotate cells
        for i in range(len(game.learning_rates)):
            for j in range(len(game.batch_sizes)):
                val = matrix[i, j]
                color = "white" if val < np.mean(matrix) else "black"
                ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                        fontsize=10, color=color, fontweight="bold")

        self.heatmap_canvas.get_figure().colorbar(im, ax=ax, shrink=0.8)
        self.heatmap_canvas.draw()

        # ── Training Curves ──
        self.curves_canvas.clear()
        ax2 = self.curves_canvas.add_subplot(111)
        history = results["spe_history"]
        epochs = range(1, len(history["train_loss"]) + 1)
        ax2.plot(epochs, history["train_loss"], color=Colors.CHART_COLORS[0],
                 label="Train Loss", linewidth=2)
        ax2.plot(epochs, history["val_loss"], color=Colors.CHART_COLORS[1],
                 label="Val Loss", linewidth=2)
        ax2_twin = ax2.twinx()
        ax2_twin.plot(epochs, history["val_accuracy"], color=Colors.CHART_COLORS[2],
                       label="Val Accuracy", linewidth=2, linestyle="--")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Loss")
        ax2_twin.set_ylabel("Accuracy")
        ax2.set_title("SPE Model — Training Curves")
        style_axis(ax2_twin)
        ax2_twin.yaxis.label.set_color(Colors.CHART_COLORS[2])

        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2_twin.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, loc="center right",
                   fontsize=8, facecolor=Colors.BG_CARD, edgecolor=Colors.BORDER,
                   labelcolor=Colors.TEXT_PRIMARY)
        self.curves_canvas.draw()

        # ── Game Tree Table ──
        for item in self.tree.get_children():
            self.tree.delete(item)

        for entry in results["game_tree_summary"]:
            is_spe = "★ SPE" if (entry["lr"] == results["best_lr"] and
                                   entry["batch_size"] == results["best_batch_size"] and
                                   entry["dropout"] == results["best_dropout"]) else ""
            self.tree.insert("", "end", values=(
                f"{entry['lr']}",
                f"{entry['batch_size']}",
                f"{entry['dropout']:.2f}",
                f"{entry['best_val_loss']:.4f}",
                f"{entry['best_val_accuracy']:.4f}",
                f"{entry['total_time']:.2f}",
                is_spe,
            ))

        self.status_bar.set_progress(100, "Stackelberg game complete!")

    def _save(self):
        """Save model and results to disk."""
        if self.current_results and self.current_model:
            model_path = save_model(
                self.current_model,
                self.current_results["dataset"],
                "Stackelberg",
                metadata={
                    "lr": self.current_results["best_lr"],
                    "batch_size": self.current_results["best_batch_size"],
                    "dropout": self.current_results.get("best_dropout", 0.3),
                    "epochs": self.current_results.get("best_epochs", 50),
                    "accuracy": self.current_results["best_val_accuracy"],
                }
            )
            results_path = save_results(self.current_results)
            self.status_bar.set_progress(
                100, f"Saved! Model: {model_path.split('/')[-1]} | Results: {results_path.split('/')[-1]}"
            )
