"""
Styled card widget for displaying metric values and information.
"""

import tkinter as tk
from tkinter import ttk
from gui.theme import Colors, Fonts


class MetricCard(tk.Frame):
    """A styled card showing a label and a large value."""

    def __init__(self, parent, title="", value="", subtitle="", color=None, **kwargs):
        super().__init__(parent, bg=Colors.BG_CARD, highlightbackground=Colors.BORDER,
                         highlightthickness=1, **kwargs)

        self.color = color or Colors.HIGHLIGHT
        self.configure(padx=0, pady=0)

        # Accent bar at top
        accent_bar = tk.Frame(self, bg=self.color, height=3)
        accent_bar.pack(fill="x", side="top")

        # Content area
        content = tk.Frame(self, bg=Colors.BG_CARD, padx=18, pady=14)
        content.pack(fill="both", expand=True)

        self.title_label = tk.Label(
            content, text=title, font=Fonts.SMALL,
            fg=Colors.TEXT_SECONDARY, bg=Colors.BG_CARD, anchor="w"
        )
        self.title_label.pack(fill="x")

        self.value_label = tk.Label(
            content, text=value, font=Fonts.SUBTITLE,
            fg=self.color, bg=Colors.BG_CARD, anchor="w"
        )
        self.value_label.pack(fill="x", pady=(4, 0))

        if subtitle:
            self.subtitle_label = tk.Label(
                content, text=subtitle, font=Fonts.TINY,
                fg=Colors.TEXT_MUTED, bg=Colors.BG_CARD, anchor="w"
            )
            self.subtitle_label.pack(fill="x", pady=(4, 0))
        else:
            self.subtitle_label = None

    def update_value(self, value, subtitle=None):
        self.value_label.configure(text=str(value))
        if subtitle and self.subtitle_label:
            self.subtitle_label.configure(text=subtitle)


class InfoCard(tk.Frame):
    """A card with a title and multi-line body text."""

    def __init__(self, parent, title="", body="", icon="", **kwargs):
        super().__init__(parent, bg=Colors.BG_CARD, highlightbackground=Colors.BORDER,
                         highlightthickness=1, **kwargs)

        content = tk.Frame(self, bg=Colors.BG_CARD, padx=20, pady=16)
        content.pack(fill="both", expand=True)

        header = tk.Frame(content, bg=Colors.BG_CARD)
        header.pack(fill="x", pady=(0, 8))

        if icon:
            tk.Label(
                header, text=icon, font=(Fonts.FAMILY, 20),
                fg=Colors.HIGHLIGHT, bg=Colors.BG_CARD
            ).pack(side="left", padx=(0, 10))

        tk.Label(
            header, text=title, font=Fonts.HEADING,
            fg=Colors.TEXT_PRIMARY, bg=Colors.BG_CARD, anchor="w"
        ).pack(side="left", fill="x", expand=True)

        self.body_label = tk.Label(
            content, text=body, font=Fonts.SMALL,
            fg=Colors.TEXT_SECONDARY, bg=Colors.BG_CARD,
            anchor="w", justify="left", wraplength=300
        )
        self.body_label.pack(fill="x")
