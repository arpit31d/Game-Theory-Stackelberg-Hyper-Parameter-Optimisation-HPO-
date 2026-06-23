import tkinter as tk
from tkinter import ttk


class Colors:
    BG_DARK = "#0f0f1a"
    BG_PRIMARY = "#1a1a2e"
    BG_SECONDARY = "#16213e"
    BG_CARD = "#1e2a45"
    BG_INPUT = "#243352"

    ACCENT = "#0f3460"
    ACCENT_LIGHT = "#1a5276"
    HIGHLIGHT = "#e94560"
    HIGHLIGHT_HOVER = "#ff6b81"
    SUCCESS = "#2ecc71"
    WARNING = "#f39c12"
    ERROR = "#e74c3c"
    INFO = "#3498db"

    TEXT_PRIMARY = "#ecf0f1"
    TEXT_SECONDARY = "#95a5a6"
    TEXT_MUTED = "#7f8c8d"
    TEXT_ACCENT = "#e94560"

    BORDER = "#2c3e6b"
    BORDER_LIGHT = "#34495e"

    GRAD_START = "#0f3460"
    GRAD_END = "#1a1a2e"

    CHART_COLORS = [
        "#e94560", "#3498db", "#2ecc71", "#f39c12",
        "#9b59b6", "#1abc9c", "#e67e22", "#e74c3c",
    ]

class Fonts:
    
    FAMILY = "Helvetica Neue"
    FAMILY_MONO = "SF Mono"

    TITLE = (FAMILY, 24, "bold")
    SUBTITLE = (FAMILY, 18, "bold")
    HEADING = (FAMILY, 15, "bold")
    BODY = (FAMILY, 13)
    BODY_BOLD = (FAMILY, 13, "bold")
    SMALL = (FAMILY, 11)
    SMALL_BOLD = (FAMILY, 11, "bold")
    TINY = (FAMILY, 10)
    MONO = (FAMILY_MONO, 12)
    BUTTON = (FAMILY, 13, "bold")
    NAV = (FAMILY, 14)
    NAV_ACTIVE = (FAMILY, 14, "bold")

def apply_theme(root):
    root.configure(bg=Colors.BG_DARK)

    style = ttk.Style()
    style.theme_use("clam")

    style.configure("TFrame", background=Colors.BG_PRIMARY)
    style.configure("Dark.TFrame", background=Colors.BG_DARK)
    style.configure("Card.TFrame", background=Colors.BG_CARD)
    style.configure("Sidebar.TFrame", background=Colors.BG_SECONDARY)

    style.configure(
        "TLabel",
        background=Colors.BG_PRIMARY,
        foreground=Colors.TEXT_PRIMARY,
        font=Fonts.BODY,
    )
    style.configure("Title.TLabel", font=Fonts.TITLE, foreground=Colors.TEXT_PRIMARY, background=Colors.BG_DARK)
    style.configure("Subtitle.TLabel", font=Fonts.SUBTITLE, foreground=Colors.TEXT_PRIMARY)
    style.configure("Heading.TLabel", font=Fonts.HEADING, foreground=Colors.TEXT_PRIMARY)
    style.configure("Body.TLabel", font=Fonts.BODY, foreground=Colors.TEXT_PRIMARY)
    style.configure("Small.TLabel", font=Fonts.SMALL, foreground=Colors.TEXT_SECONDARY)
    style.configure("Muted.TLabel", font=Fonts.SMALL, foreground=Colors.TEXT_MUTED)
    style.configure("Accent.TLabel", font=Fonts.BODY_BOLD, foreground=Colors.HIGHLIGHT)
    style.configure("Success.TLabel", font=Fonts.BODY_BOLD, foreground=Colors.SUCCESS)
    style.configure("Card.TLabel", background=Colors.BG_CARD, foreground=Colors.TEXT_PRIMARY)
    style.configure("CardTitle.TLabel", background=Colors.BG_CARD, foreground=Colors.TEXT_PRIMARY, font=Fonts.HEADING)
    style.configure("CardValue.TLabel", background=Colors.BG_CARD, foreground=Colors.HIGHLIGHT, font=Fonts.SUBTITLE)
    style.configure("Sidebar.TLabel", background=Colors.BG_SECONDARY, foreground=Colors.TEXT_PRIMARY, font=Fonts.NAV)
    style.configure("SidebarActive.TLabel", background=Colors.ACCENT, foreground=Colors.TEXT_PRIMARY, font=Fonts.NAV_ACTIVE)
    style.configure("Dark.TLabel", background=Colors.BG_DARK, foreground=Colors.TEXT_PRIMARY)

    style.configure(
        "TButton",
        background=Colors.ACCENT,
        foreground=Colors.TEXT_PRIMARY,
        font=Fonts.BUTTON,
        padding=(20, 10),
        borderwidth=0,
    )
    style.map(
        "TButton",
        background=[("active", Colors.ACCENT_LIGHT), ("disabled", Colors.BG_CARD)],
        foreground=[("disabled", Colors.TEXT_MUTED)],
    )

    style.configure(
        "Accent.TButton",
        background=Colors.HIGHLIGHT,
        foreground="#ffffff",
        font=Fonts.BUTTON,
        padding=(20, 10),
    )
    style.map(
        "Accent.TButton",
        background=[("active", Colors.HIGHLIGHT_HOVER), ("disabled", Colors.BG_CARD)],
    )

    style.configure(
        "Success.TButton",
        background=Colors.SUCCESS,
        foreground="#ffffff",
        font=Fonts.BUTTON,
        padding=(20, 10),
    )
    style.map(
        "Success.TButton",
        background=[("active", "#27ae60")],
    )

    style.configure("Nav.TButton", background=Colors.BG_SECONDARY, foreground=Colors.TEXT_PRIMARY,
                    font=Fonts.NAV, padding=(15, 12), borderwidth=0, anchor="w")
    style.map("Nav.TButton",
              background=[("active", Colors.ACCENT), ("selected", Colors.ACCENT)])

    style.configure(
        "TCombobox",
        fieldbackground=Colors.BG_INPUT,
        background=Colors.ACCENT,
        foreground=Colors.TEXT_PRIMARY,
        arrowcolor=Colors.TEXT_PRIMARY,
        selectbackground=Colors.ACCENT,
        selectforeground=Colors.TEXT_PRIMARY,
        padding=8,
    )
    style.map("TCombobox", fieldbackground=[("readonly", Colors.BG_INPUT)])

    style.configure(
        "TProgressbar",
        troughcolor=Colors.BG_CARD,
        background=Colors.HIGHLIGHT,
        thickness=8,
    )
    style.configure(
        "Green.Horizontal.TProgressbar",
        troughcolor=Colors.BG_CARD,
        background=Colors.SUCCESS,
    )

    style.configure(
        "TScale",
        background=Colors.BG_PRIMARY,
        troughcolor=Colors.BG_CARD,
        sliderthickness=20,
    )

    style.configure("TSeparator", background=Colors.BORDER)

    style.configure(
        "Treeview",
        background=Colors.BG_CARD,
        foreground=Colors.TEXT_PRIMARY,
        rowheight=30,
        fieldbackground=Colors.BG_CARD,
        font=Fonts.SMALL,
        borderwidth=0,
    )
    style.configure(
        "Treeview.Heading",
        background=Colors.ACCENT,
        foreground=Colors.TEXT_PRIMARY,
        font=Fonts.SMALL_BOLD,
        borderwidth=0,
    )
    style.map(
        "Treeview",
        background=[("selected", Colors.ACCENT_LIGHT)],
        foreground=[("selected", Colors.TEXT_PRIMARY)],
    )

    style.configure(
        "TNotebook",
        background=Colors.BG_DARK,
        borderwidth=0,
    )
    style.configure(
        "TNotebook.Tab",
        background=Colors.BG_SECONDARY,
        foreground=Colors.TEXT_SECONDARY,
        font=Fonts.BODY_BOLD,
        padding=(15, 8),
    )
    style.map(
        "TNotebook.Tab",
        background=[("selected", Colors.ACCENT)],
        foreground=[("selected", Colors.TEXT_PRIMARY)],
    )

    style.configure(
        "TLabelframe",
        background=Colors.BG_CARD,
        foreground=Colors.TEXT_PRIMARY,
        bordercolor=Colors.BORDER,
    )
    style.configure(
        "TLabelframe.Label",
        background=Colors.BG_CARD,
        foreground=Colors.HIGHLIGHT,
        font=Fonts.HEADING,
    )

    return style
