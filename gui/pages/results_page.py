"""
Results & Validation page — detailed metrics, confusion matrix, saved models.
"""

import tkinter as tk
from tkinter import ttk
import threading
import numpy as np
import os

from gui.theme import Colors, Fonts
from gui.widgets.card import MetricCard
from gui.widgets.plot_canvas import PlotCanvas, style_axis
from gui.widgets.progress_bar import StatusBar
from core.datasets import get_dataset_names, load_dataset
from core.model import create_model
from core.trainer import full_evaluation
from core.utils import list_saved_models, list_saved_results, load_results, load_model, save_results


class ResultsPage(tk.Frame):
    def __init__(self, parent, app_ref, **kwargs):
        super().__init__(parent, bg=Colors.BG_DARK, **kwargs)
        self.app_ref = app_ref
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
        tk.Label(header, text="✅  Results & Validation", font=Fonts.TITLE, fg=Colors.TEXT_PRIMARY, bg=Colors.BG_DARK).pack(anchor="w")
        tk.Label(header, text="Detailed metrics, confusion matrices, and model verification", font=Fonts.SMALL, fg=Colors.TEXT_SECONDARY, bg=Colors.BG_DARK).pack(anchor="w", pady=(4,0))

        # ── Controls ──
        ctrl = tk.LabelFrame(self.scroll_frame, text="  Load Results  ", bg=Colors.BG_CARD, fg=Colors.HIGHLIGHT, font=Fonts.HEADING, padx=20, pady=15, bd=1, relief="solid", highlightbackground=Colors.BORDER, highlightthickness=1)
        ctrl.pack(fill="x", padx=30, pady=10)

        row1 = tk.Frame(ctrl, bg=Colors.BG_CARD); row1.pack(fill="x", pady=5)
        tk.Label(row1, text="Source:", font=Fonts.BODY_BOLD, fg=Colors.TEXT_PRIMARY, bg=Colors.BG_CARD).pack(side="left", padx=(0,10))
        self.source_var = tk.StringVar(value="Latest Run")
        ttk.Combobox(row1, textvariable=self.source_var, values=["Latest Run","Saved File"], state="readonly", width=15).pack(side="left", padx=(0,20))

        tk.Label(row1, text="Method:", font=Fonts.BODY_BOLD, fg=Colors.TEXT_PRIMARY, bg=Colors.BG_CARD).pack(side="left", padx=(0,10))
        self.method_var = tk.StringVar(value="Stackelberg")
        self.method_combo = ttk.Combobox(row1, textvariable=self.method_var, values=["Stackelberg","Grid Search","Random Search","Bayesian (Optuna)"], state="readonly", width=20)
        self.method_combo.pack(side="left")

        btn_frame = tk.Frame(ctrl, bg=Colors.BG_CARD); btn_frame.pack(fill="x", pady=(10,5))
        ttk.Button(btn_frame, text="📂  Load Results", style="Accent.TButton", command=self._load_results).pack(side="left")
        ttk.Button(btn_frame, text="🔄  Verify Model", style="TButton", command=self._verify_model).pack(side="left", padx=(15,0))
        ttk.Button(btn_frame, text="📋  Refresh Files", style="TButton", command=self._refresh_files).pack(side="left", padx=(15,0))

        self.status_bar = StatusBar(self.scroll_frame); self.status_bar.pack(fill="x", padx=30, pady=5)

        res = tk.Frame(self.scroll_frame, bg=Colors.BG_DARK, padx=30); res.pack(fill="x", pady=10)

        # Metric cards
        cards = tk.Frame(res, bg=Colors.BG_DARK); cards.pack(fill="x", pady=10)
        self.card_acc = MetricCard(cards, title="Test Accuracy", value="—", color=Colors.SUCCESS)
        self.card_acc.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")
        self.card_prec = MetricCard(cards, title="Precision", value="—", color=Colors.INFO)
        self.card_prec.grid(row=0, column=1, padx=5, pady=5, sticky="nsew")
        self.card_rec = MetricCard(cards, title="Recall", value="—", color=Colors.WARNING)
        self.card_rec.grid(row=0, column=2, padx=5, pady=5, sticky="nsew")
        self.card_f1 = MetricCard(cards, title="F1 Score", value="—", color=Colors.HIGHLIGHT)
        self.card_f1.grid(row=0, column=3, padx=5, pady=5, sticky="nsew")
        self.card_loss = MetricCard(cards, title="Test Loss", value="—", color=Colors.ERROR)
        self.card_loss.grid(row=0, column=4, padx=5, pady=5, sticky="nsew")
        for i in range(5): cards.columnconfigure(i, weight=1)

        # Plots
        plots = tk.Frame(res, bg=Colors.BG_DARK); plots.pack(fill="x", pady=10)
        self.cm_canvas = PlotCanvas(plots, figsize=(5,4))
        self.cm_canvas.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")
        self.metrics_canvas = PlotCanvas(plots, figsize=(5,4))
        self.metrics_canvas.grid(row=0, column=1, padx=5, pady=5, sticky="nsew")
        plots.columnconfigure(0, weight=1); plots.columnconfigure(1, weight=1)

        # Classification report
        tk.Label(res, text="Classification Report", font=Fonts.HEADING, fg=Colors.TEXT_PRIMARY, bg=Colors.BG_DARK).pack(anchor="w", pady=(10,5))
        self.report_text = tk.Text(res, height=12, bg=Colors.BG_CARD, fg=Colors.TEXT_PRIMARY, font=Fonts.MONO, relief="flat", bd=10, insertbackground=Colors.TEXT_PRIMARY, state="disabled")
        self.report_text.pack(fill="x", pady=5)

        # Saved files
        tk.Label(res, text="Saved Models & Results", font=Fonts.HEADING, fg=Colors.TEXT_PRIMARY, bg=Colors.BG_DARK).pack(anchor="w", pady=(15,5))
        ff = tk.Frame(res, bg=Colors.BG_DARK); ff.pack(fill="x", pady=5)
        cols = ("type","filename","path")
        self.files_tree = ttk.Treeview(ff, columns=cols, show="headings", height=6)
        self.files_tree.heading("type", text="Type"); self.files_tree.heading("filename", text="Filename"); self.files_tree.heading("path", text="Path")
        self.files_tree.column("type", width=80); self.files_tree.column("filename", width=300); self.files_tree.column("path", width=400)
        self.files_tree.pack(fill="x", expand=True)

        tk.Frame(self.scroll_frame, bg=Colors.BG_DARK, height=30).pack()
        self._refresh_files()

    def _load_results(self):
        source = self.source_var.get()
        method = self.method_var.get()

        if source == "Latest Run":
            if hasattr(self.app_ref, 'latest_results') and method in self.app_ref.latest_results:
                results = self.app_ref.latest_results[method]
                self._display_results(results)
                self.status_bar.set_progress(100, f"Loaded latest {method} results")
            else:
                self.status_bar.set_progress(0, f"No latest results for {method}. Run it first!")
        else:
            # Load from saved files
            saved = list_saved_results()
            method_key = method.replace(" ", "_").replace("(", "").replace(")", "")
            matching = [f for f in saved if method_key in os.path.basename(f)]
            if matching:
                data = load_results(matching[-1])
                self._display_results(data)
                self.status_bar.set_progress(100, f"Loaded from: {os.path.basename(matching[-1])}")
            else:
                self.status_bar.set_progress(0, "No saved results found for this method")

    def _display_results(self, results):
        tr = results.get("test_results", {})
        self.card_acc.update_value(f"{tr.get('accuracy', 0):.4f}")
        self.card_prec.update_value(f"{tr.get('precision', 0):.4f}")
        self.card_rec.update_value(f"{tr.get('recall', 0):.4f}")
        self.card_f1.update_value(f"{tr.get('f1', 0):.4f}")
        self.card_loss.update_value(f"{tr.get('test_loss', 0):.4f}")

        # Confusion matrix
        self.cm_canvas.clear()
        cm = tr.get("confusion_matrix")
        if cm:
            ax = self.cm_canvas.add_subplot(111)
            cm_arr = np.array(cm)
            im = ax.imshow(cm_arr, cmap="Blues", aspect="auto")
            ax.set_title("Confusion Matrix"); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
            for i in range(cm_arr.shape[0]):
                for j in range(cm_arr.shape[1]):
                    color = "white" if cm_arr[i,j] > cm_arr.max()/2 else "black"
                    ax.text(j, i, str(int(cm_arr[i,j])), ha="center", va="center", fontsize=12, color=color, fontweight="bold")
            ax.set_xticks(range(cm_arr.shape[1])); ax.set_yticks(range(cm_arr.shape[0]))
        self.cm_canvas.draw()

        # Metrics radar-style bar chart
        self.metrics_canvas.clear()
        ax2 = self.metrics_canvas.add_subplot(111)
        metric_names = ["Accuracy", "Precision", "Recall", "F1"]
        metric_vals = [tr.get('accuracy',0), tr.get('precision',0), tr.get('recall',0), tr.get('f1',0)]
        colors_list = [Colors.SUCCESS, Colors.INFO, Colors.WARNING, Colors.HIGHLIGHT]
        bars = ax2.barh(metric_names, metric_vals, color=colors_list, alpha=0.85, height=0.6)
        ax2.set_xlim(0, 1.1); ax2.set_title("Test Metrics Overview")
        for bar, val in zip(bars, metric_vals):
            ax2.text(bar.get_width()+0.01, bar.get_y()+bar.get_height()/2, f"{val:.4f}", va="center", fontsize=10, color=Colors.TEXT_PRIMARY)
        self.metrics_canvas.draw()

        # Classification report
        report = tr.get("classification_report", "No classification report available.")
        self.report_text.configure(state="normal")
        self.report_text.delete("1.0", "end")
        self.report_text.insert("1.0", report)
        self.report_text.configure(state="disabled")

    def _verify_model(self):
        """Load a saved model and re-evaluate it to verify reproducibility."""
        method = self.method_var.get()
        self.status_bar.set_progress(10, "Searching for saved model...")

        models = list_saved_models()
        method_key = method.replace(" ", "_").replace("(", "").replace(")", "")
        matching = [f for f in models if method_key in os.path.basename(f)]

        if not matching:
            self.status_bar.set_progress(0, "No saved model found. Save one first!")
            return

        def run():
            try:
                filepath = matching[-1]
                self.after(0, lambda: self.status_bar.set_progress(30, f"Loading: {os.path.basename(filepath)}"))

                import torch
                checkpoint = torch.load(filepath, map_location="cpu", weights_only=False)
                ds_name = checkpoint.get("dataset", "Iris")
                meta = checkpoint.get("metadata", {})

                data = load_dataset(ds_name, batch_size=meta.get("batch_size", 32))
                model = create_model(data["num_features"], data["num_classes"], dropout=meta.get("dropout", 0.3))
                model.load_state_dict(checkpoint["model_state_dict"])

                self.after(0, lambda: self.status_bar.set_progress(60, "Re-evaluating model on test set..."))
                test_results = full_evaluation(model, data["test_loader"], data["class_names"])

                results = {
                    "method": f"{method} (Verified)",
                    "dataset": ds_name,
                    "test_results": test_results,
                    "best_lr": meta.get("lr", "?"),
                    "best_batch_size": meta.get("batch_size", "?"),
                    "best_val_accuracy": meta.get("accuracy", "?"),
                }

                self.after(0, lambda: self._display_results(results))
                self.after(0, lambda: self.status_bar.set_progress(100, f"✅ Model verified! Test Acc: {test_results['accuracy']:.4f}"))
            except Exception as e:
                self.after(0, lambda: self.status_bar.set_progress(0, f"Error: {e}"))

        threading.Thread(target=run, daemon=True).start()

    def _refresh_files(self):
        for item in self.files_tree.get_children(): self.files_tree.delete(item)
        for f in list_saved_models():
            self.files_tree.insert("", "end", values=("Model", os.path.basename(f), f))
        for f in list_saved_results():
            self.files_tree.insert("", "end", values=("Results", os.path.basename(f), f))
