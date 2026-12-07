"""CT figures: loss of the recommendation vs. cost and certificate-based stopping cost
(figures/Shepp-Logan/Loss-Certificate.pdf), and reconstructions for four parameter choices
(figures/Shepp-Logan/reconstructions.pdf). Needs the archived runs in results/ (see README)."""
from src.problems import ct_problem
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
import numpy as np
import os
import matplotlib as mpl
import json
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, LogFormatterMathtext, MultipleLocator
from matplotlib.colors import LogNorm
from create_figures import plot_loss_curves, compute_stopping_data, plot_stopping_cost, plot_ground_truth_and_sinogram, reconstruct_shepp_logan

RUNS_PATH = "results/shepp-logan/runs"
LOOKUP_PATH = "configs/data/shepp-logan/2-parameter-lookup-128x128-100angles-100rays.json"
os.makedirs("figures/Shepp-Logan", exist_ok=True)

METHODS = {
    "tight_biased_ucb_fixed-1e-2": {
        "pattern": "tight_biased_ucb_fixed-1e-2_seed*.json",
        "label": "Fixed high accuracy",
        "class": "fixed-high",
    },
    "tight_biased_ucb_fixed-1e1": {
        "pattern": "tight_biased_ucb_fixed-1e1_seed*.json",
        "label": "Fixed medium accuracy",
        "class": "fixed-medium",
    },
    "tight_biased_ucb_fixed-1e3": {
        "pattern": "tight_biased_ucb_fixed-1e3_seed*.json",
        "label": "Fixed low accuracy",
        "class": "fixed-low",
    },
    "polynomial-p=1": {
        "pattern": "tight_biased_ucb_polynomial_p=1_seed*.json",
        "label": "Polynomial bias decay (p=1)",
        "class": "polynomial-p=1",
    },
    "polynomial-p=2": {
        "pattern": "tight_biased_ucb_polynomial_p=2_seed*.json",
        "label": "Polynomial bias decay (p=2)",
        "class": "polynomial-p=2",
    },
    "tight_biased_ucb_exploration-tied-0.01": {
        "pattern": "tight_biased_ucb_exploration_tied-0.01_seed*.json",
        "label": "Exploration tied (c=0.01)",
        "class": "exploration-tied-0.01",
    },
}

##### Fig 5.4: Reconstructions #####

n = 128
bip, vip = ct_problem(n=n)
xs, ys = bip.sample_data(1)
x_true = xs[0]


n_recon_cols = 4  
fig = plt.figure(figsize=(11, 4.2))
gs = fig.add_gridspec(
    2, 2 + n_recon_cols, width_ratios=[3, 0.4] + [3] * n_recon_cols, wspace=0.2, hspace=0.07)

axes_gt = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])]
plot_ground_truth_and_sinogram(x_true, vip, n, ys, axes_gt)

axes_recon = np.empty((2, n_recon_cols), dtype=object)
for i in range(n_recon_cols):
    axes_recon[0, i] = fig.add_subplot(gs[0, i + 2])
    axes_recon[1, i] = fig.add_subplot(gs[1, i + 2])

reconstruct_shepp_logan(axes_recon[:, 0], 1e-5, 0.002031, 1e-3, vip=vip,
                        x_true=x_true, n=n, ys=ys, title="Optimal Parameters")  
reconstruct_shepp_logan(axes_recon[:, 1], 1e-5, 1e-5,    1e-3, vip=vip,
                        x_true=x_true, n=n, ys=ys, title="Low Reg.")  
reconstruct_shepp_logan(axes_recon[:, 2], 1e-2, 1e-2,    1e-3, vip=vip,
                        x_true=x_true, n=n, ys=ys, title="Medium Reg.") 
reconstruct_shepp_logan(axes_recon[:, 3], 1e-1, 1e-1,    1e-3,
                        vip=vip, x_true=x_true, n=n, ys=ys, title="High Reg.")


ax_sep = fig.add_subplot(gs[:, 1])
ax_sep.axis("off")
ax_sep.axvline(0.1, color="black", linewidth=1, ymin=0.02, ymax=0.98)
ax_sep.text(1.3, 0.75, "Reconstructions", rotation=90, va="center",
            ha="center", fontsize=11, transform=ax_sep.transAxes, fontweight="bold")
ax_sep.text(1.3, 0.25, "Absolute Error\n(pointwise)", rotation=90, va="center",
            ha="center", fontsize=11, transform=ax_sep.transAxes, fontweight="bold")
ax_last = axes_recon[1, -1]
cax = ax_last.inset_axes([1.04, 0.0, 0.05, 1.0])   
cb = fig.colorbar(ax_last.images[0], cax=cax)
cb.ax.tick_params(labelsize=10)

fig.tight_layout()
fig.savefig("figures/Shepp-Logan/reconstructions.pdf",
            bbox_inches="tight", dpi=300)
plt.show()



###### Fig 5.5: Losses ######

fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
common_kwargs = dict(
    run_path=RUNS_PATH,
    lookup_path=LOOKUP_PATH,
    methods=METHODS,
    normalize_by=128**2
)

plot_loss_curves(
    **common_kwargs,
    ax=axes[0],
    idx_criterion="lcb_idx_history",
    x_axis="cost",
    agg="mean",
    xscale="log",
    ylabel="Mean loss of UCB estimate",
    steps=100
)

stopping_data = compute_stopping_data(
    RUNS_PATH, LOOKUP_PATH, METHODS, normalize_by=128**2,
)
plot_stopping_cost(
    RUNS_PATH, LOOKUP_PATH, METHODS, ax=axes[1], data=stopping_data, normalize_by=128**2,
)
fig.tight_layout()
fig.savefig("figures/Shepp-Logan/Loss-Certificate.pdf",
            bbox_inches="tight", dpi=300)
plt.show()



