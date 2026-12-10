"""Pictures written by the experiments, in one style: a colour-blind-safe palette (Okabe-Ito, as the
figures of the theory notes), no frame on the top and right, and 200 dots per inch, so that they stay
sharp on high-resolution screens and when zoomed on the guided page."""
import matplotlib

matplotlib.use("Agg")
from cycler import cycler  # noqa: E402

OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]

matplotlib.rcParams.update({
    "savefig.dpi": 200,
    "axes.prop_cycle": cycler(color=OKABE_ITO),
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 10,
    "axes.labelsize": 10,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "lines.linewidth": 1.8,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})
