"""Single-column vector figures in the thesis's serif style."""
import matplotlib as mpl
import matplotlib.pyplot as plt

from common import FIG_DIR

WIDTH = 5.85
mpl.rcParams.update({
    "font.family": "serif", "font.size": 11,
    "legend.fontsize": 10.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "pdf.fonttype": 42,
})


def save(fig, stem):
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)
