"""Single-column vector figures in the thesis's serif style."""
import matplotlib as mpl
import matplotlib.pyplot as plt

from common import FIG_DIR

WIDTH = 5.85
BLUE = "#17659A"
TEAL = "#087E68"
ORANGE = "#B34B17"
PURPLE = "#75449D"
GOLD = "#946200"
SLATE = "#526375"
WINE = "#932F63"
METHOD_COLOURS = {
    "SC": BLUE, "NSC": TEAL, "MSC": PURPLE, "MSCN": ORANGE, "CQR": GOLD,
    "MAE-band": SLATE, "Gauss": WINE, "MSC-true": TEAL,
}
PATH_COLOURS = (SLATE, BLUE, ORANGE, PURPLE)
mpl.rcParams.update({
    "font.family": "serif", "font.size": 11,
    "legend.fontsize": 10.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "pdf.fonttype": 42,
})


def save(fig, stem):
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=200)
    plt.close(fig)
