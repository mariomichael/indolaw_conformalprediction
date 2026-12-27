"""Plot the reference error tail, adapted from experiments/04_make_figures.py."""
import matplotlib.pyplot as plt
import numpy as np

from common import load_primary
from figures.style import BLUE, ORANGE, WIDTH, save


def make():
    errors = [np.abs(d["y_te"] - d["g_te"]) for d in load_primary().values()]
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0), layout="constrained")
    grid = np.linspace(0, 10, 401)
    survival = np.mean([(e[:, None] > grid * e.mean()).mean(0) for e in errors], axis=0)
    ax.plot(grid[survival > 0], survival[survival > 0] * 100, color=BLUE, lw=1.7)
    for x in (1, 2, 3):
        y = 100 * np.mean([(e > x * e.mean()).mean() for e in errors])
        ax.plot(x, y, "o", color=ORANGE)
        ax.annotate(f"{y:.1f}%", (x, y), xytext=(5, 9), textcoords="offset points")
        ax.axvline(x, color=".55", linestyle=":" if x != 2 else "--", lw=.8)
    ax.set(yscale="log", xlim=(0, 10), xlabel="Absolute error (multiples of split MAE)",
           ylabel="Test cases above threshold (%)")
    ax.grid(axis="y", which="major", alpha=.25)
    save(fig, "fig01_point_error")


if __name__ == "__main__":
    make()
