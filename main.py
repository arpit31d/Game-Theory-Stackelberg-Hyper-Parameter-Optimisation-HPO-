"""
Stackelberg Game for Hyperparameter Optimisation
Entry point — launches the GUI application.
"""

import tkinter as tk
from gui.app import App


def main():
    root = tk.Tk()

    # macOS-specific settings
    try:
        root.tk.call("tk", "scaling", 2.0)
    except Exception:
        pass

    app = App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
