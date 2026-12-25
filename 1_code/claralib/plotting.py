"""Shared figure style and helpers (Okabe-Ito colours, single-column width, 600 dpi PNG).

Plain matplotlib on the seaborn whitegrid style, drawn at the final print width of a single column
(89 mm), Okabe-Ito colours with a distinct line style or marker per series, 600 dpi PNG.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import paths

paths.FIGURES.mkdir(parents=True, exist_ok=True)

mm = lambda x: x / 25.4
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.2, "lines.markersize": 4,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#333333",
    "grid.color": "#cccccc", "grid.linewidth": 0.5, "grid.alpha": 0.6, "axes.axisbelow": True,
    "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
    "savefig.dpi": 600, "savefig.pad_inches": 0.03,
})
OI = {"blue": "#0072B2", "verm": "#D55E00", "green": "#009E73", "orange": "#E69F00", "sky": "#56B4E9", "purple": "#CC79A7"}
NAMES = {"sylhet": "Early diabetes", "thyroid": "Thyroid", "stroke": "Stroke", "pbc": "Biliary cirrhosis", "rotterdam": "Rotterdam",
         "icu": "ICU survival", "pima": "Pima Indians", "wdbc": "Breast cancer WI", "heart": "Heart disease", "biopsy": "Breast biopsy",
         "cardiac": "Heart failure", "birthwt": "Birth weight", "nodules": "Lung nodules", "prostate": "Prostatectomy",
         "stranded": "Stranded stay", "melanoma": "Melanoma", "lungca": "Lung cancer", "ncbirths": "NC births"}


def save(fig, name):
    fig.savefig(paths.figure(name), bbox_inches="tight")
    plt.close(fig)
