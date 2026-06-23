"""
Custom animated progress bar widget.
"""

import tkinter as tk
from gui.theme import Colors, Fonts


class StatusBar(tk.Frame):
    """
    Status bar with progress indicator and message.
    """

    def __init__(self, parent, **kwargs):
        super().__init__(parent, bg=Colors.BG_DARK, **kwargs)

        self.message_var = tk.StringVar(value="Ready")
        self.progress_var = tk.DoubleVar(value=0)

        # Message label
        self.message_label = tk.Label(
            self, textvariable=self.message_var,
            font=Fonts.SMALL, fg=Colors.TEXT_SECONDARY,
            bg=Colors.BG_DARK, anchor="w"
        )
        self.message_label.pack(fill="x", padx=10, pady=(4, 2))

        # Progress bar background
        self.bar_frame = tk.Frame(self, bg=Colors.BG_CARD, height=6)
        self.bar_frame.pack(fill="x", padx=10, pady=(0, 4))
        self.bar_frame.pack_propagate(False)

        # Progress bar fill
        self.bar_fill = tk.Frame(self.bar_frame, bg=Colors.HIGHLIGHT, height=6)
        self.bar_fill.place(x=0, y=0, relwidth=0, relheight=1)

    def set_progress(self, value, message=None):
        """Set progress (0-100) and optional message."""
        self.progress_var.set(value)
        if message:
            self.message_var.set(message)

        fraction = max(0, min(value / 100.0, 1.0))
        self.bar_fill.place(x=0, y=0, relwidth=fraction, relheight=1)

        if value >= 100:
            self.bar_fill.configure(bg=Colors.SUCCESS)
        else:
            self.bar_fill.configure(bg=Colors.HIGHLIGHT)

        self.update_idletasks()

    def reset(self):
        """Reset progress bar."""
        self.set_progress(0, "Ready")
        self.bar_fill.configure(bg=Colors.HIGHLIGHT)
