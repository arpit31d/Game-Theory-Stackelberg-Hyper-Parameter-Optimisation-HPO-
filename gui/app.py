

import tkinter as tk
from tkinter import ttk

from gui.theme import Colors, Fonts, apply_theme
from gui.pages.home_page import HomePage
from gui.pages.stackelberg_page import StackelbergPage
from gui.pages.baseline_page import BaselinePage
from gui.pages.comparison_page import ComparisonPage
from gui.pages.results_page import ResultsPage


class App:
    

    def __init__(self, root):
        self.root = root
        self.root.title("Game Theory: Stackleberg HPO")
        self.root.geometry("1280x800")
        self.root.minsize(1000, 700)

        self.latest_results = {}

        apply_theme(self.root)

        self.main_frame = tk.Frame(self.root, bg=Colors.BG_DARK)
        self.main_frame.pack(fill="both", expand=True)

        self.sidebar = tk.Frame(self.main_frame, bg=Colors.BG_SECONDARY, width=220)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        self.content = tk.Frame(self.main_frame, bg=Colors.BG_DARK)
        self.content.pack(side="left", fill="both", expand=True)

        self._build_sidebar()

        self.pages = {}
        self.current_page = None
        self._create_pages()

        self.navigate("home")

    def _build_sidebar(self):

        logo_frame = tk.Frame(self.sidebar, bg=Colors.BG_SECONDARY, padx=15, pady=20)
        logo_frame.pack(fill="x")

        tk.Label(
            logo_frame, text="⚡", font=(Fonts.FAMILY, 28),
            fg=Colors.HIGHLIGHT, bg=Colors.BG_SECONDARY
        ).pack(anchor="w")

        tk.Label(
            logo_frame, text="Stackelberg",
            font=(Fonts.FAMILY, 18, "bold"),
            fg=Colors.TEXT_PRIMARY, bg=Colors.BG_SECONDARY
        ).pack(anchor="w")

        tk.Label(
            logo_frame, text="Game Theory HPO",
            font=Fonts.SMALL,
            fg=Colors.TEXT_MUTED, bg=Colors.BG_SECONDARY
        ).pack(anchor="w")

        ttk.Separator(self.sidebar, orient="horizontal").pack(fill="x", padx=10, pady=10)

        self.nav_buttons = {}
        nav_items = [
            ("home", "🏠  Dashboard"),
            ("stackelberg", "🎯  Stackelberg Game"),
            ("baselines", "🔍  Baseline Methods"),
            ("comparison", "📊  Compare All"),
            ("results", "✅  Results & Validation"),
        ]

        for page_id, label in nav_items:
            btn = tk.Label(
                self.sidebar, text=label,
                font=Fonts.NAV, fg=Colors.TEXT_SECONDARY,
                bg=Colors.BG_SECONDARY, anchor="w",
                padx=20, pady=12, cursor="hand2"
            )
            btn.pack(fill="x")
            btn.bind("<Button-1>", lambda e, pid=page_id: self.navigate(pid))
            btn.bind("<Enter>", lambda e, b=btn: b.configure(bg=Colors.ACCENT_LIGHT, fg=Colors.TEXT_PRIMARY))
            btn.bind("<Leave>", lambda e, b=btn, pid=page_id: self._reset_nav_style(b, pid))
            self.nav_buttons[page_id] = btn

        bottom = tk.Frame(self.sidebar, bg=Colors.BG_SECONDARY)
        bottom.pack(side="bottom", fill="x", padx=15, pady=15)

        tk.Label(
            bottom, text="Study 4: HPO",
            font=Fonts.TINY, fg=Colors.TEXT_MUTED, bg=Colors.BG_SECONDARY
        ).pack(anchor="w")

        tk.Label(
            bottom, text="PyTorch + Optuna",
            font=Fonts.TINY, fg=Colors.TEXT_MUTED, bg=Colors.BG_SECONDARY
        ).pack(anchor="w")

    def _create_pages(self):
    
        self.pages["home"] = HomePage(self.content, navigate_callback=self.navigate)
        self.pages["stackelberg"] = StackelbergPage(self.content, app_ref=self)
        self.pages["baselines"] = BaselinePage(self.content, app_ref=self)
        self.pages["comparison"] = ComparisonPage(self.content, app_ref=self)
        self.pages["results"] = ResultsPage(self.content, app_ref=self)

    def navigate(self, page_id):

        if self.current_page:
            self.pages[self.current_page].pack_forget()

        for pid, btn in self.nav_buttons.items():
            if pid == page_id:
                btn.configure(bg=Colors.ACCENT, fg=Colors.TEXT_PRIMARY, font=Fonts.NAV_ACTIVE)
            else:
                btn.configure(bg=Colors.BG_SECONDARY, fg=Colors.TEXT_SECONDARY, font=Fonts.NAV)

        self.pages[page_id].pack(fill="both", expand=True)
        self.current_page = page_id

    def _reset_nav_style(self, btn, page_id):
        if page_id == self.current_page:
            btn.configure(bg=Colors.ACCENT, fg=Colors.TEXT_PRIMARY)
        else:
            btn.configure(bg=Colors.BG_SECONDARY, fg=Colors.TEXT_SECONDARY)
