import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as C


def setup():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.edgecolor": "#999999", "axes.labelcolor": C.C_TEXT, "text.color": C.C_TEXT,
        "xtick.color": "#555555", "ytick.color": "#555555",
        "axes.grid": True, "grid.color": C.C_GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False,
    })
    return plt
