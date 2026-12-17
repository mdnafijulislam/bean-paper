"""One figure style for the whole paper (Springer widths, Okabe-Ito colours)."""

import matplotlib as mpl

MM = 1 / 25.4
SINGLE_COL = 84 * MM   # inches
DOUBLE_COL = 174 * MM

OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7",
             "#56B4E9", "#F0E442", "#000000"]
SOURCE_COLORS = {"public_[37]": "#0072B2", "authors_phone": "#E69F00"}
SOURCE_LABELS = {"public_[37]": "Public dataset [37]", "authors_phone": "Authors (phone)"}
SPLIT_COLORS = {"train": "#0072B2", "val": "#E69F00", "test": "#009E73"}


def apply():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.5,
        "axes.axisbelow": True, "axes.prop_cycle": mpl.cycler(color=OKABE_ITO),
        "savefig.dpi": 600, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save(fig, path_stem):
    """Save vector PDF plus 600 dpi PNG."""
    fig.savefig(f"{path_stem}.pdf")
    fig.savefig(f"{path_stem}.png")
