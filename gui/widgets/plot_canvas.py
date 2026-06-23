"""
Matplotlib-embedded plot widget for tkinter.
"""

import tkinter as tk
import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend first
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from gui.theme import Colors, Fonts


def create_figure(figsize=(6, 4), dpi=100):
    """Create a matplotlib Figure with dark theme styling."""
    fig = Figure(figsize=figsize, dpi=dpi, facecolor=Colors.BG_CARD)
    fig.subplots_adjust(left=0.12, right=0.95, top=0.92, bottom=0.12)
    return fig


def style_axis(ax):
    """Apply dark theme to a matplotlib axis."""
    ax.set_facecolor(Colors.BG_CARD)
    ax.tick_params(colors=Colors.TEXT_SECONDARY, labelsize=9)
    ax.xaxis.label.set_color(Colors.TEXT_SECONDARY)
    ax.yaxis.label.set_color(Colors.TEXT_SECONDARY)
    ax.title.set_color(Colors.TEXT_PRIMARY)
    ax.title.set_fontsize(12)
    for spine in ax.spines.values():
        spine.set_color(Colors.BORDER)
    ax.grid(True, alpha=0.15, color=Colors.TEXT_MUTED)


class PlotCanvas(tk.Frame):
    """Embeddable matplotlib canvas widget."""

    def __init__(self, parent, figsize=(6, 4), dpi=100, **kwargs):
        super().__init__(parent, bg=Colors.BG_CARD, **kwargs)

        self.fig = create_figure(figsize=figsize, dpi=dpi)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def get_figure(self):
        return self.fig

    def clear(self):
        self.fig.clear()

    def draw(self):
        self.canvas.draw_idle()

    def add_subplot(self, *args, **kwargs):
        ax = self.fig.add_subplot(*args, **kwargs)
        style_axis(ax)
        return ax
