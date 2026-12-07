"""Signal-denoising figures: reconstructions,losses, certificates and GP posterior 
 (figures/Signal_Denoising/). Needs the archived runs in results/ (see README)."""
import numpy as np
import os
import matplotlib as mpl
import json
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, LogFormatterMathtext, MultipleLocator
from matplotlib.colors import LogNorm
from create_figures import plot_loss_curves, plot_certificate_curves, plot_gp_posterior_and_marginals, plot_signal_denoising_reconstruction


RUNS_PATH = "results/signal_denoising/runs"
POLYNOMIAL_P2_PATH = RUNS_PATH + \
    "/tight_biased_ucb_polynomial_p=2_bmax=10_seed000.json"
LOOKUP_PATH = "configs/data/signal_denoising/2-parameter-nu=-2.5.json"
os.makedirs("figures/Signal_Denoising", exist_ok=True)


METHODS = {
    "tight_biased_ucb_fixed-1e-8": {
        "pattern": "tight_biased_ucb_fixed-1e-8_seed*.json",
        "label": "BOVIP fixed high accuracy",
        "class": "fixed-high",
    },
    "tight_biased_ucb_fixed-1e-4": {
        "pattern": "tight_biased_ucb_fixed-1e-4_seed*.json",
        "label": "BOVIP fixed medium accuracy",
        "class": "fixed-medium",
    },
    "tight_biased_ucb_fixed-10": {
        "pattern": "tight_biased_ucb_fixed-10_seed*.json",
        "label": "BOVIP fixed low accuracy",
        "class": "fixed-low",
    },
    "polynomial-p=1": {
        "pattern": "tight_biased_ucb_polynomial_p=1_bmax=10_seed*.json",
        "label": "Polynomial bias decay (p=1)",
        "class": "polynomial-p=1",
    },
    "polynomial-p=2": {
        "pattern": "tight_biased_ucb_polynomial_p=2_bmax=10_seed*.json",
        "label": "Polynomial bias decay (p=2)",
        "class": "polynomial-p=2",
    },
}

##### Fig 5.1: Reconstructions #####
fig = plt.figure(figsize=(11, 4.5))

gs = fig.add_gridspec(
    2, 4,
    width_ratios=[1.5, 1.5, 1.5, 0.3],
    hspace=0.2,
    wspace=0.25,
)

ax = np.empty((2, 3), dtype=object)

ax[0, 0] = fig.add_subplot(gs[0, 0])
ax[1, 0] = fig.add_subplot(gs[1, 0])

for i in range(1, 3):
    ax[0, i] = fig.add_subplot(gs[0, i], sharey=ax[0, 0])
    ax[1, i] = fig.add_subplot(gs[1, i], sharey=ax[1, 0])

# legend only in top row
ax_leg = fig.add_subplot(gs[0, 3])
ax_leg.axis("off")
ax_leg_bottom = fig.add_subplot(gs[1, 3])
ax_leg_bottom.axis("off")

with open(POLYNOMIAL_P2_PATH) as f:
    run = json.load(f)

lut = pd.read_json(LOOKUP_PATH)

# 1: BO-selected parameters
params_idx = run["lcb_idx_history"][-1]
params = (
    lut["lambda"][params_idx],
    lut["tau"][params_idx],
    lut["nu"][params_idx]
)
print(params)
plot_signal_denoising_reconstruction(axs=ax[:, 0], params=params)


# 2: Low Tik, low TV
params = (1e-3, 1e-3, 1e-3)
print(params)
plot_signal_denoising_reconstruction(axs=ax[:, 1], params=params)

# 3: High Tik, low TV
params = (1e-1, 1e-3, 1e-3)
print(params)
plot_signal_denoising_reconstruction(axs=ax[:, 2], params=params)

handles, labels = ax[0, 0].get_legend_handles_labels()
handles_err, labels_err = ax[1, 0].get_legend_handles_labels()

for a in ax[0, :]:
    leg = a.get_legend()
    if leg is not None:
        leg.remove()
    a.xaxis.set_major_locator(MultipleLocator(0.2))
    a.yaxis.set_major_locator(MultipleLocator(0.2))
for a in ax[1, :]:
    leg = a.get_legend()
    if leg is not None:
        leg.remove()
for a in ax.flat:
    a.tick_params(
        axis="both",
        labelsize=8,
        length=3,
        width=0.6
    )
    for spine in a.spines.values():
        spine.set_linewidth(0.4)
    a.tick_params(width=0.4)

ax_leg.legend(
    handles,
    labels,
    loc="upper left",
    # frameon=False,
    fontsize=10,
    bbox_to_anchor=(-0.5, 1.03)
)
ax_leg_bottom.legend(
    handles_err,
    labels_err,
    loc="upper left",
    fontsize=11,
    # frameon=False,
    bbox_to_anchor=(-0.5, 1.03)
)
titles = [
    "BOVIP (Ours)",
    "Low Tik, Low TV",
    "High Tik, Low TV",
]
for i, title in enumerate(titles):
    ax[0, i].set_title(
        title,
        fontsize=11,
        fontweight="bold"
    )
fig.tight_layout()
fig.savefig(
    "figures/Signal_Denoising/Reconstructions.pdf",
    bbox_inches="tight",
    dpi=300
)
plt.show()

###### Fig 5.2: Losses ######

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
common_kwargs = dict(
    run_path=RUNS_PATH,
    lookup_path=LOOKUP_PATH,
    steps=100,
    methods=METHODS,
    ylim=7,
    xscale="linear",
    yscale="linear"
)
plot_loss_curves(
    **common_kwargs,
    ax=axes[0],
    idx_criterion="lcb_idx_history",
    x_axis="cost",
    agg="mean",
    ylabel="Mean loss of UCB minimizer",

)
plot_loss_curves(
    **common_kwargs,
    ax=axes[1],
    idx_criterion="best_idx_history",
    x_axis="cost",
    agg="mean",
    ylabel="Mean loss of posterior mean minimizer",
)
for a in axes.flat:
    a.tick_params(
        axis="both",
        labelsize=8,
        length=3,
        width=0.6
    )
    for spine in a.spines.values():
        spine.set_linewidth(0.4)
    a.tick_params(width=0.4)
    a.grid(
        True,
        which="major",
        linestyle="-",
        linewidth=0.6,
        alpha=0.2,
    )
leg = axes[0].get_legend()
if leg is not None:
    leg.remove()
fig.tight_layout()
plt.show()
fig.savefig("figures/Signal_Denoising/Losses.pdf")

###### Fig 5.3: Certificates ######

fig, axes = plt.subplots(1, 1, figsize=(5, 4))
common_kwargs = dict(
    run_path=RUNS_PATH,
    lookup_path=LOOKUP_PATH,
)

plot_certificate_curves(
    **common_kwargs,
    ax=axes,
    title="",
    methods=METHODS,
    xscale="linear",
    normalize_by=256,
    # methods=tight_method_filtered
)
fig.suptitle(
    "",
    fontsize=20,
    y=1.02,
)
axes.tick_params(
    axis="both",
    labelsize=7,
    length=3,
    width=0.6
)
for spine in axes.spines.values():
    spine.set_linewidth(0.4)
axes.tick_params(width=0.4)
axes.grid(
    True,
    which="major",
    linestyle="-",
    linewidth=0.6,
    alpha=0.2,
)
fig.tight_layout()
plt.show()
fig.savefig("figures/Signal_Denoising/Certificates.pdf")

##### Posterior Predictive #####

fig, axes = plt.subplots(
    2, 2,
    figsize=(10, 6),
)
common_kwargs = dict(
    run_path=POLYNOMIAL_P2_PATH,
    lookup_path=LOOKUP_PATH,
    steps=400
)
plot_gp_posterior_and_marginals(
    **common_kwargs,
    ax=axes,
    band="ucb", acquisition="tight_biased_ucb"
)

fig.tight_layout()
fig.savefig("figures/Signal_Denoising/Posterior_Predictive.pdf")
plt.show()



