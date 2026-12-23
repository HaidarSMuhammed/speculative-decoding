"""Shared look of the figures: dark card, thin marks, three series colours."""
import matplotlib as mpl

BG, PANEL, GRID = "#0d1117", "#0d1117", "#262c36"
TEXT, MUTED = "#e6edf3", "#8b949e"
BLUE, ORANGE, AQUA, GREY = "#338ced", "#e76624", "#00a888", "#8b949e"


def use():
    mpl.rcParams.update({
        "figure.facecolor": BG, "savefig.facecolor": BG, "axes.facecolor": PANEL,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": TEXT, "text.color": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.grid": True, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 11,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.frameon": False, "legend.fontsize": 10,
        "lines.linewidth": 2, "font.family": "DejaVu Sans", "figure.dpi": 100, "savefig.dpi": 200})
