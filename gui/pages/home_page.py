"""
Home/Dashboard page — landing page with project overview and quick-start cards.
"""

import tkinter as tk
from tkinter import ttk
from gui.theme import Colors, Fonts
from gui.widgets.card import InfoCard


class HomePage(tk.Frame):
    """Landing page with project description and navigation cards."""

    def __init__(self, parent, navigate_callback, **kwargs):
        super().__init__(parent, bg=Colors.BG_DARK, **kwargs)
        self.navigate = navigate_callback
        self._build_ui()

    def _build_ui(self):
        # Scrollable container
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

        # ── Hero Section ──
        hero = tk.Frame(self.scroll_frame, bg=Colors.BG_DARK, padx=40, pady=30)
        hero.pack(fill="x")

        tk.Label(
            hero, text="⚡ Stackelberg Game",
            font=(Fonts.FAMILY, 32, "bold"), fg=Colors.HIGHLIGHT,
            bg=Colors.BG_DARK
        ).pack(anchor="w")

        tk.Label(
            hero, text="Hyperparameter Optimisation via Game Theory",
            font=Fonts.SUBTITLE, fg=Colors.TEXT_PRIMARY,
            bg=Colors.BG_DARK
        ).pack(anchor="w", pady=(4, 0))

        tk.Label(
            hero,
            text=(
                "Finding the best hyperparameters (learning rate, batch size, dropout, epochs) using Stackelberg game theory.\n"
                "The leader proposes hyperparameters, the follower (MLP) responds with validation loss,\n"
                "and backward induction finds the Subgame Perfect Equilibrium."
            ),
            font=Fonts.BODY, fg=Colors.TEXT_SECONDARY, bg=Colors.BG_DARK,
            justify="left", wraplength=700
        ).pack(anchor="w", pady=(12, 0))

        # ── Separator ──
        ttk.Separator(self.scroll_frame, orient="horizontal").pack(fill="x", padx=40, pady=20)

        # ── Quick Start Cards ──
        cards_title = tk.Frame(self.scroll_frame, bg=Colors.BG_DARK, padx=40)
        cards_title.pack(fill="x")
        tk.Label(
            cards_title, text="Quick Start",
            font=Fonts.HEADING, fg=Colors.TEXT_PRIMARY, bg=Colors.BG_DARK
        ).pack(anchor="w")

        cards_frame = tk.Frame(self.scroll_frame, bg=Colors.BG_DARK, padx=40, pady=10)
        cards_frame.pack(fill="x")

        # Navigation cards
        nav_cards = [
            {
                "title": "Stackelberg Game",
                "body": "Run backward induction on the hyperparameter game tree. "
                        "Configure learning rates, batch sizes, and epochs, then "
                        "find the Subgame Perfect Equilibrium.",
                "icon": "🎯",
                "page": "stackelberg",
            },
            {
                "title": "Baseline Methods",
                "body": "Compare with Grid Search, Random Search, and Bayesian "
                        "Optimisation (Optuna). Run any baseline with configurable trials.",
                "icon": "🔍",
                "page": "baselines",
            },
            {
                "title": "Compare All Methods",
                "body": "Run all 4 methods on a dataset and see side-by-side "
                        "comparisons with accuracy, trials, and timing charts.",
                "icon": "📊",
                "page": "comparison",
            },
            {
                "title": "Results & Validation",
                "body": "View detailed metrics, confusion matrices, classification "
                        "reports, and saved model information. Load and verify models.",
                "icon": "✅",
                "page": "results",
            },
        ]

        for i, card_info in enumerate(nav_cards):
            row = i // 2
            col = i % 2

            card_container = tk.Frame(cards_frame, bg=Colors.BG_DARK)
            card_container.grid(row=row, column=col, padx=8, pady=8, sticky="nsew")

            card = InfoCard(
                card_container,
                title=card_info["title"],
                body=card_info["body"],
                icon=card_info["icon"],
            )
            card.pack(fill="both", expand=True)

            # Make card clickable
            page = card_info["page"]
            card.bind("<Button-1>", lambda e, p=page: self.navigate(p))
            for child in card.winfo_children():
                child.bind("<Button-1>", lambda e, p=page: self.navigate(p))
                for grandchild in child.winfo_children():
                    grandchild.bind("<Button-1>", lambda e, p=page: self.navigate(p))

            # Hover effects
            def on_enter(e, c=card):
                c.configure(highlightbackground=Colors.HIGHLIGHT)
            def on_leave(e, c=card):
                c.configure(highlightbackground=Colors.BORDER)

            card.bind("<Enter>", on_enter)
            card.bind("<Leave>", on_leave)

        cards_frame.columnconfigure(0, weight=1)
        cards_frame.columnconfigure(1, weight=1)

        # ── Methodology Section ──
        ttk.Separator(self.scroll_frame, orient="horizontal").pack(fill="x", padx=40, pady=20)

        method_frame = tk.Frame(self.scroll_frame, bg=Colors.BG_DARK, padx=40, pady=10)
        method_frame.pack(fill="x")

        tk.Label(
            method_frame, text="How It Works",
            font=Fonts.HEADING, fg=Colors.TEXT_PRIMARY, bg=Colors.BG_DARK
        ).pack(anchor="w", pady=(0, 10))

        steps = [
            ("1. Define the Game",
             "Leader chooses from learning rates, batch sizes, dropouts, and epochs search space"),
            ("2. Follower Responds",
             "For each leader move, train the MLP and record the best validation loss"),
            ("3. Backward Induction",
             "Work backwards through the game tree to find the optimal leader strategy"),
            ("4. Subgame Perfect Equilibrium",
             "The SPE is the hyperparameter pair that yields the best overall outcome"),
            ("5. Compare & Validate",
             "Compare against Grid, Random, and Bayesian search to measure efficiency"),
        ]

        for title, desc in steps:
            step_frame = tk.Frame(method_frame, bg=Colors.BG_DARK)
            step_frame.pack(fill="x", pady=4)

            tk.Label(
                step_frame, text=title,
                font=Fonts.BODY_BOLD, fg=Colors.HIGHLIGHT, bg=Colors.BG_DARK
            ).pack(anchor="w")

            tk.Label(
                step_frame, text=desc,
                font=Fonts.SMALL, fg=Colors.TEXT_SECONDARY, bg=Colors.BG_DARK
            ).pack(anchor="w", padx=(20, 0))

        # Bottom padding
        tk.Frame(self.scroll_frame, bg=Colors.BG_DARK, height=40).pack()
