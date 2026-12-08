"""Plot styling shared by the MVTec figures."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Default categorical palette, fixed order
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#7d5bd6", "#2fb3c7", "#8c6d3f"]
PCA_COLOR = "0.45"


def style_auroc_axis(ax):
    ax.axhline(0.5, color="gray", ls=":", lw=1)
    ax.set_ylim(0, 1.02)
    ax.grid(axis="y", color="0.9", lw=0.8)


def style_error_axis(ax):
    """Log error on the x-axis, with better reconstruction to the right."""
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("mean reconstruction error on normal test images (MSE, log)")


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
