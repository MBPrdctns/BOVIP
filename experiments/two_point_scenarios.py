"""Two independent points under three bias scenarios: uncorrected GP-UCB vs. bias-aware GP-LCB (BOVIP).
Setup as in Example 3.2. Evaluates the accuracy schedule from the example and two additional schedules (decaying bias and constant bias).
"""
import argparse
import os

import numpy as np
import matplotlib.pyplot as plt

STAR = 0   # index of lambda*; lambda- has index 1
COL = {False: "#D55E00", True: "#0072B2"}
LBL = {False: "GP-UCB (bias ignored)", True: "BOVIP (bias-aware)"}


def beta(t, n_points=2, delta=0.05):
    return 2.0 * np.log(n_points * t ** 2 * np.pi ** 2 / (6.0 * delta))


def _adv(sel):
    return np.where(sel == STAR, 1.0, -1.0)


# each scenario: (panel title, (t, sel, B, rng) -> (bias, bias bound)), vectorised over runs
SCENARIOS = {
    "early":    ("Early bias (Ex. 3.2)", lambda t, s, B, r: (_adv(s) * B * (t <= 2), np.full(s.shape, B * (t <= 2)))),
    "decaying": ("Decaying bias, $B/t$", lambda t, s, B, r: (_adv(s) * B / t, np.full(s.shape, B / t))),
    "constant": ("Constant bias, $B$", lambda t, s, B, r: (_adv(s) * B, np.full(s.shape, float(B)))),
}


def simulate(scenario, B, Delta, sigma, T, seeds, aware, delta=0.05, seed=0):
    """Vectorised over `seeds` runs. Returns per-run selection share, recommendation share and
    whether the final certificate eta_T is valid (eta_T >= true gap of the recommendation)."""
    rng = np.random.default_rng(seed)
    bias_fn = SCENARIOS[scenario][1]
    f = np.array([-Delta, 0.0])
    S, M, Bh = np.zeros((seeds, 2)), np.zeros((seeds, 2)), np.zeros((seeds, 2))
    n_sel, n_rec = np.zeros(seeds), np.zeros(seeds)
    rows = np.arange(seeds)
    # point evaluated at t = 1, the other one at t = 2
    first = rng.integers(0, 2, seeds)

    def bounds(n_obs):
        mu = S / (sigma ** 2 + M)
        sd = sigma / np.sqrt(sigma ** 2 + M)
        rho = Bh / (sigma ** 2 + M) if aware else 0.0
        sb = np.sqrt(beta(n_obs + 1, delta=delta))
        return mu - sb * sd - rho, mu + sb * sd + rho

    for t in range(1, T + 1):
        lcb, ucb = bounds(t - 1)
        if t - 1 >= 2:
            n_rec += np.argmin(ucb, axis=1) == STAR
        if t == 1:
            sel = first
        elif t == 2:
            sel = 1 - first
        else:
            sel = np.argmin(lcb, axis=1)
            n_sel += sel == STAR
        b, bh = bias_fn(t, sel, B, rng)
        y = f[sel] + b + sigma * rng.standard_normal(seeds)
        S[rows, sel] += y
        M[rows, sel] += 1
        Bh[rows, sel] += bh
    lcb, ucb = bounds(T)
    rec = np.argmin(ucb, axis=1)
    n_rec += rec == STAR
    eta = ucb[rows, rec] - lcb.min(axis=1)
    valid = eta >= f[rec] - f.min()
    return 100 * n_sel / (T - 2), 100 * n_rec / (T - 1), valid


def plot_selection(args, B_grid):
    """Selection share over the bias level, one panel per scenario."""
    keys = list(SCENARIOS)
    fig, axes = plt.subplots(1, len(keys), figsize=(
        3.5 * len(keys), 2.8), sharex=True, sharey=True)
    for ax, sc in zip(axes, keys):
        for aware in (False, True):
            vals = np.array([simulate(sc, B, args.Delta, args.sigma,
                            args.T, args.seeds, aware)[0] for B in B_grid])
            m, s = vals.mean(axis=1), vals.std(axis=1)
            ax.fill_between(B_grid / args.Delta, m - s, m + s,
                            color=COL[aware], alpha=0.15, linewidth=0)
            ax.plot(B_grid / args.Delta, m, "o-", ms=3,
                    lw=1.8, color=COL[aware], label=LBL[aware])
        ax.set_title(SCENARIOS[sc][0], fontsize=12)
        ax.set_ylim(-3, 103)
        ax.grid(alpha=0.3, ls="--")
        ax.set_xlabel(r"bias level $B/\Delta$")
    axes[0].set_ylabel(r"% of iterations evaluating $\lambda^\star$")
    axes[-1].legend(fontsize=11, loc="upper right")
    fig.tight_layout()
    name = "two_point_scenarios_" + "_".join(keys) + "_selection"
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(
            args.out, f"{name}.{ext}"), bbox_inches="tight", dpi=200)
    print(f"figure written to {args.out}/{name}.png")


def print_summary(args):
    B = args.B_report * args.Delta
    print(
        f"B = {args.B_report} Delta: select / recommend lambda* (%), certificate valid at T (%)")
    for sc in SCENARIOS:
        for aware in (False, True):
            s, r, v = simulate(sc, B, args.Delta, args.sigma,
                               args.T, args.seeds, aware)
            print(
                f"  {SCENARIOS[sc][0]:32s} {LBL[aware]:22s} {s.mean():5.1f} / {r.mean():5.1f}   {100 * v.mean():5.1f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--Delta", type=float, default=1.0)
    p.add_argument("--sigma", type=float, default=0.1)
    p.add_argument("--T", type=int, default=100)
    p.add_argument("--seeds", type=int, default=500)
    p.add_argument("--B_max", type=float, default=6.0,
                   help="largest bias level, in units of Delta")
    p.add_argument("--n_B", type=int, default=25,
                   help="number of bias levels in the sweep")
    p.add_argument("--B_report", type=float, default=3.0,
                   help="bias level (units of Delta) for the printed summary")
    p.add_argument("--out", default="figures/Two-Point")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    B_grid = np.linspace(0.0, args.B_max, args.n_B) * args.Delta
    plot_selection(args, B_grid)
    print_summary(args)


if __name__ == "__main__":
    main()
