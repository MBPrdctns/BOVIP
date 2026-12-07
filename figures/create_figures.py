"""Plotting functions shared by the figure scripts (loss, certificate and stopping curves, GP posterior,
reconstructions). The run-based plots take `methods`, a dict defined in the figure scripts:
{name: {"pattern": file name pattern of the result files, "label": legend label,
"class": key into CLASS_STYLES (colour and marker)}}."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from src.BO.surrogate import GPSurrogateModel
from src.BO.acquisition import confidence_beta
from src.problems import signal_denoising_problem
import glob
import json
import os
from scipy.linalg import cho_solve
import warnings

CLASS_STYLES = {
    "fixed-high": {
        "color": "#0072B2",   # blue
        "marker": "o",
    },
    "fixed-low": {
        "color": "#E66F00",   # green
        "marker": "s",
    },
    "fixed-medium": {
        "color": "#d6242f",   # red
        "marker": "D",
    },
    "polynomial-p=1": {
        "color": "#009E73",   # reddish purple
        "marker": "^",
    },
    "polynomial-p=2": {
        "color": "#CC79A7",   # purple
        "marker": "X",
    },
    "exploration-tied-0.01": {
        "color": "#000000",   # black
        "marker": "v",
    },
}


def plot_loss_curves(
    run_path,
    lookup_path,
    methods,
    ax=None,
    steps=100,
    idx_criterion="best_idx_history",
    agg="mean",
    x_axis="cost",  # "cost" or "iteration"
    xlabel=None,
    ylabel="Mean loss of MAP estimate",
    title="",
    xscale="log",
    yscale="log",
    ylim=None,
    normalize_by=1
):
    grid_search_df = pd.read_json(lookup_path).set_index("idx")

    if x_axis not in {"cost", "iteration"}:
        raise ValueError("x_axis must be either 'cost' or 'iteration'")

    # Cost plots use a common grid of cumulative inner solver iterations;
    # iteration plots use the outer iterations 1, ..., steps.
    if x_axis == "cost":
        x_grid = np.linspace(0, 1e7, 5000)
        if xlabel is None:
            xlabel = "Cumulative inner solver iterations"
    else:
        x_grid = np.arange(1, steps + 1)
        if xlabel is None:
            xlabel = "Iteration"

    def losses_at_x(run, x_grid, grid_search_df):
        best_idx_history = np.asarray(
            run[idx_criterion][1:steps + 1],
            dtype=int
        )

        if x_axis == "cost":
            cumulative_costs = np.cumsum(run["cost_history"][:steps])

            history_indices = (
                np.searchsorted(cumulative_costs, x_grid, side="right") - 1
            )

            losses = np.full(len(x_grid), np.nan)

            valid = (
                (history_indices >= 0)
                & (x_grid <= cumulative_costs[-1])
            )

            param_indices = best_idx_history[history_indices[valid]]

            losses[valid] = (
                grid_search_df["loss"]
                .reindex(param_indices)
                .to_numpy()
            )

        else:
            # One loss value per outer iteration.
            n = min(len(best_idx_history), len(x_grid))

            losses = np.full(len(x_grid), np.nan)

            param_indices = best_idx_history[:n]

            losses[:n] = (
                grid_search_df["loss"]
                .reindex(param_indices)
                .to_numpy()
            )
        normalized_losses = losses / normalize_by
        return normalized_losses

    if ax is None:
        fig, ax = plt.subplots(figsize=(7.5, 4.1))
    else:
        fig = ax.figure

    for method_name, method_cfg in methods.items():
        paths = sorted(glob.glob(os.path.join(
            run_path, method_cfg["pattern"])))

        if not paths:
            print(f"No files found for {method_name}")
            continue

        all_losses = []
        for path in paths:
            with open(path) as f:
                run = json.load(f)
            if len(run["idx_history"]) < run["meta"]["n_iterations"]:
                warnings.warn(f"Skipping incomplete run: {path} "
                              f"({len(run['idx_history'])}/{run['meta']['n_iterations']} iterations)")
                continue  # skip incomplete runs
            all_losses.append(losses_at_x(run, x_grid, grid_search_df))

        all_losses = np.asarray(all_losses)

        # Only show x values where every seed has data.
        n_valid = np.sum(~np.isnan(all_losses), axis=0)
        mask = n_valid == len(all_losses)

        class_style = CLASS_STYLES[method_cfg["class"]]
        color = class_style["color"]
        marker = class_style["marker"]
        agg_losses = np.full(len(x_grid), np.nan)
        lower = np.full(len(x_grid), np.nan)
        upper = np.full(len(x_grid), np.nan)
        if mask.any():
            valid = all_losses[:, mask]

        if agg == "median":
            agg_losses[mask] = np.nanquantile(valid, 0.5, axis=0)
            lower[mask] = np.nanquantile(valid, 0.025, axis=0)
            upper[mask] = np.nanquantile(valid, 0.975, axis=0)

        else:
            m = np.nanmean(valid, axis=0)
            s = np.nanstd(valid, axis=0)

            agg_losses[mask] = m
            # A log axis cannot show values <= 0, so there the band is left out where mean - std <= 0;
            # a linear axis shows the full band (it may extend below the axis).
            lower[mask] = m - \
                s if yscale == "linear" else np.where(m - s > 0, m - s, np.nan)
            upper[mask] = m + s
        ax.fill_between(
            x_grid,
            lower,
            upper,
            color=color,
            alpha=0.08,
            linewidth=0,
            zorder=1,
        )
        ax.plot(
            x_grid,
            agg_losses,
            color=color,
            linestyle="-",
            linewidth=2.2,
            marker=marker,
            markersize=4.5,
            markevery=0.08,
            markeredgecolor="black",
            markeredgewidth=0.4,
            solid_capstyle="round",
            label=method_cfg["label"],
            zorder=3,
        )

        valid_endpoint = np.where(~np.isnan(agg_losses))[0]

        if len(valid_endpoint) > 0:
            last_idx = valid_endpoint[-1]

            ax.scatter(
                x_grid[last_idx],
                agg_losses[last_idx],
                color=color,
                marker=marker,
                s=35,
                edgecolor="black",
                linewidth=0.6,
                zorder=5,
            )
    optimal_loss = float(grid_search_df["loss"].min()) / normalize_by
    ax.set_ylim(optimal_loss / 1.1, ylim)
    ax.axhline(
        optimal_loss,
        color="red",
        linestyle="--",
        linewidth=1.2,
        alpha=0.8,
        label="Optimal loss",
        zorder=2,
    )

    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title)
    ax.set_xscale(xscale)
    ax.set_yscale(yscale)

    ax.grid(
        True,
        which="major",
        linestyle="--",
        alpha=0.35
    )
    ax.grid(
        True,
        which="minor",
        linestyle=":",
        alpha=0.08,
        linewidth=0.7
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(
        axis="both",
        which="both",
        top=False,
        right=False,
        labelsize=8,
    )
    leg = ax.legend(
        loc="upper right",
        frameon=True,
        borderpad=0.45,
        labelspacing=0.35,
        handlelength=2.5,
        handletextpad=0.7,
        fontsize=10
    )
    leg.get_frame().set_linewidth(1.0)
    fig.tight_layout()
    return fig


def plot_signal_denoising_reconstruction(axs, params, seed=42):
    ax_rec, ax_err = axs

    bip, vip = signal_denoising_problem(seed=seed)
    xs, ys = bip.sample_data(3)
    vip.set_parameters(params)
    vip.update_convexity_parameters()

    x_true = xs[0]

    x_hat, _, _ = vip.solve(
        ys[0],
        x0=np.zeros_like(x_true),
        accuracy=1e-12,
        x0tol=20,
        method="lbfgs"
    )
    x_values = np.linspace(0, 1, len(x_hat))
    # reconstruction
    ax_rec.plot(
        x_values,
        ys[0],
        label="Noisy Observation",
        linestyle=":",
        color="grey",
        alpha=0.8,
        linewidth=1.8
    )
    ax_rec.plot(
        x_values,
        x_true,
        label="True Signal",
        color="blue",
        linewidth=2.2
    )
    ax_rec.plot(
        x_values,
        x_hat,
        label="Recovered Signal",
        linestyle="--",
        color="red",
        linewidth=1.2
    )

    ax_rec.set_ylim(-0.15, 1.15)

    # error
    error = np.abs(x_hat - x_true)
    l1_error = np.linalg.norm(x_hat - x_true, ord=1)

    ax_err.plot(
        x_values,
        error,
        color="black",
        linewidth=1.2,
        label=r"$|\hat{x}-x_{\rm true}|$"
    )
    ax_err.text(
        0.97, 0.95,
        rf"$\|\hat{{x}} - x_{{\rm true}}\|_1 = {l1_error:.3f}$",
        transform=ax_err.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        bbox=dict(
            boxstyle="round,pad=0.25",
            facecolor="white",
            edgecolor="black",
            linewidth=0.5,
            alpha=0.9,
        )
    )

    ax_err.set_xlabel("x")
    ax_err.legend(loc="center")

    return l1_error


def reconstruct_shepp_logan(axs, lam, tau, nu, vip, x_true, n, ys, accuracy=1e-12, title=""):
    ax_rec, ax_err = axs
    vip.set_parameters((lam, tau, nu))
    vip.update_convexity_parameters()

    x_hat, n_iters, measured_bias = vip.solve(
        ys[0],
        x0=np.zeros_like(x_true),
        accuracy=accuracy,
        x0tol=n * n,
        method="lbfgs",
    )

    x_true_img = x_true.reshape(n, n).T
    x_hat_img = x_hat.reshape(n, n).T
    l1_error = np.linalg.norm(x_hat - x_true, ord=1)

    vmax = x_true_img.max()
    ax_rec.imshow(x_hat_img, cmap="grey", vmin=0, vmax=vmax)
    ax_err.imshow(np.abs(x_hat_img - x_true_img),
                  cmap="magma", vmin=0, vmax=0.3)

    for ax in axs:
        ax.set_xticks([])
        ax.set_yticks([])
    ax_rec.set_title(f"{title}", fontsize=11, fontweight="bold")

    return x_hat, l1_error, n_iters


def plot_ground_truth_and_sinogram(x_true, vip, n, ys, axs):
    ax_true, ax_sino = axs

    x_true_img = x_true.reshape(n, n).T
    ax_true.imshow(x_true_img, cmap="grey", vmin=0, vmax=x_true_img.max())
    ax_true.set_title("Ground truth", fontsize=11, fontweight="bold")

    n_angles = len(vip.bip.theta)
    # (n_angles, num_rays) -- matches compute_A's ray_row = angle_idx*num_rays + ray_idx
    sinogram = ys[0].reshape(n_angles, -1)
    ax_sino.imshow(sinogram, cmap="grey")
    ax_sino.set_title("Sinogram", fontsize=11, fontweight="bold")

    for ax in axs:
        ax.set_xticks([])
        ax.set_yticks([])


def plot_certificate_curves(
    run_path,
    lookup_path,
    methods,
    ax=None,
    xlabel="Iteration",
    ylabel=r"Rescaled certificate: $\eta_t \,/\, n_x$",
    xscale="log",
    title="",
    normalize_by=1,
    steps=400,
    x_axis="iteration",
):

    if x_axis not in {"iteration", "cost"}:
        raise ValueError("x_axis must be either 'iteration' or 'cost'")

    if x_axis == "cost" and xlabel == "Iteration":
        xlabel = "Cumulative inner solver iterations"

    def load_certificate_curve(path):
        with open(path) as f:
            run = json.load(f)

        cert = np.asarray(
            [np.nan if c is None else c for c in run["certificate_history"]],
            float,
        )
        cert = cert[1:steps + 1] / normalize_by   # drop step 0 (None)

        if x_axis == "iteration":
            x = np.arange(1, len(cert) + 1)
        else:
            x = np.cumsum(np.asarray(run["cost_history"][:len(cert)], float))
        return x, cert

    all_curves = {}

    for method_name, method_cfg in methods.items():
        paths = sorted(glob.glob(os.path.join(
            run_path, method_cfg["pattern"])))

        if not paths:
            print(f"No files found for {method_name}")
            continue

        curves = []

        for path in paths:
            x, cert = load_certificate_curve(path)

            if len(cert) > 0:
                curves.append((x, cert))

        if curves:
            all_curves[method_name] = curves

    if not all_curves:
        raise ValueError(
            f"No matching result files found in:\n{run_path}"
        )

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4.5))
    else:
        fig = ax.figure

    for method_name, curves in all_curves.items():

        if x_axis == "iteration":
            # Seeds can have different lengths, so pad shorter histories with NaN.
            max_len = max(
                len(cert)
                for _, cert in curves
            )

            mat = np.full(
                (len(curves), max_len),
                np.nan,
            )

            for i, (_, cert) in enumerate(curves):
                mat[i, :len(cert)] = cert

            x_plot = np.arange(
                1,
                max_len + 1,
            )

        else:
            # Common cumulative-cost grid across seeds.
            max_cost = max(
                x[-1]
                for x, _ in curves
                if len(x) > 0
            )

            x_plot = np.linspace(
                0,
                max_cost,
                5000,
            )

            mat = np.full(
                (len(curves), len(x_plot)),
                np.nan,
            )

            for i, (cost, cert) in enumerate(curves):

                history_indices = (
                    np.searchsorted(
                        cost,
                        x_plot,
                        side="right",
                    ) - 1
                )

                valid = (
                    (history_indices >= 0)
                    & (x_plot <= cost[-1])
                )

                mat[i, valid] = cert[
                    history_indices[valid]
                ]

        mean = np.nanmean(
            mat,
            axis=0,
        )

        std = np.nanstd(
            mat,
            axis=0,
        )

        lo = mean - std
        hi = mean + std

        label = methods[method_name]["label"]

        marker = CLASS_STYLES[
            methods[method_name]["class"]
        ]["marker"]

        color = CLASS_STYLES[
            methods[method_name]["class"]
        ]["color"]

        line, = ax.plot(
            x_plot,
            mean,
            linestyle="-",
            linewidth=1.7,
            label=label,
            marker=marker,
            markevery=0.08,
            color=color,
        )

        ax.fill_between(
            x_plot,
            lo,
            hi,
            color=line.get_color(),
            alpha=0.2,
            linewidth=0,
        )

    ax.set_yscale("log")
    ax.set_xscale(xscale)

    ax.set_xlabel(
        xlabel,
        fontsize=11,
    )

    ax.set_ylabel(
        ylabel,
        fontsize=11,
    )
    ax.tick_params(
        axis="both",
        which="both",
        top=False,
        right=False,
        labelsize=8,
    )
    ax.set_title(
        title,
        fontsize=13,
    )

    ax.grid(
        True,
        which="both",
        linestyle="--",
        alpha=0.35,
    )

    ax.legend(
        fontsize=8,
        loc="lower left",
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    return fig


def compute_stopping_data(
    run_path,
    lookup_path,
    methods,
    eps_grid=None,
    normalize_by=1,
):
    """
    Certificate-based stopping rule: for every threshold eps, stop at the first
    step s whose certificate is <= eps.
    """
    if eps_grid is None:
        eps_grid = np.logspace(np.log10(5), np.log10(5000), 40) / normalize_by
    eps_grid = np.asarray(eps_grid, dtype=float)

    out = {}
    for method_name, cfg in methods.items():
        paths = sorted(glob.glob(os.path.join(run_path, cfg["pattern"])))
        if not paths:
            print(f"No files found for {method_name}")
            continue

        costs = []
        for path in paths:
            with open(path) as f:
                run = json.load(f)
            if len(run["idx_history"]) < run["meta"]["n_iterations"]:
                warnings.warn(f"Skipping incomplete run: {path}")
                continue

            cert = np.array(
                [np.inf if c is None else c for c in run["certificate_history"]],
                dtype=float,
            ) / normalize_by
            cum = np.cumsum(np.asarray(run["cost_history"], dtype=float))

            hit = cert[None, :] <= eps_grid[:, None]
            reached = hit.any(axis=1)
            s = hit.argmax(axis=1)

            costs.append(np.where(reached, cum[np.maximum(s - 1, 0)], np.nan))

        out[method_name] = {
            "cost": np.asarray(costs),
            "eps": eps_grid,
        }
    return out


def _style_axes(ax):
    ax.grid(True, which="major", linestyle="--", alpha=0.35)
    ax.grid(True, which="minor", linestyle=":", alpha=0.08, linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", which="both", top=False, right=False)


def plot_stopping_cost(
    run_path,
    lookup_path,
    methods,
    ax=None,
    data=None,
    normalize_by=1,
    min_frac=0.9,
    xlabel=r"Certificate threshold $\varepsilon$",
    ylabel="Cumulative inner solver iterations at stopping",
    **data_kwargs,
):
    """
    Cost needed to certify eps: mean over the seeds that reach eps, with a
    mean +/- std band. The line is solid where at least `min_frac` of the seeds
    reach eps, dotted (no band) where between 50% and `min_frac` do, and absent
    below that.
    """
    if data is None:
        data = compute_stopping_data(
            run_path, lookup_path, methods, normalize_by=normalize_by, **data_kwargs
        )
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 4.2))
    fig = ax.figure

    for name, d in data.items():
        cfg = methods[name]
        color = CLASS_STYLES[cfg["class"]]["color"]
        marker = CLASS_STYLES[cfg["class"]]["marker"]
        eps = d["eps"]
        frac = np.mean(~np.isnan(d["cost"]), axis=0)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(d["cost"], axis=0)
            std = np.nanstd(d["cost"], axis=0)

        lo = mean - std
        hi = mean + std

        solid = frac >= min_frac
        dotted = (frac > 0.5) & ~solid
        ax.fill_between(
            eps,
            np.where(solid, lo, np.nan),
            np.where(solid, hi, np.nan),
            color=color,
            alpha=0.12,
            linewidth=0,
            zorder=1,
        )

        ax.plot(
            eps,
            np.where(solid | dotted, mean, np.nan),
            color=color,
            linestyle=":",
            linewidth=1.6,
            zorder=2,
        )

        ax.plot(
            eps,
            np.where(solid, mean, np.nan),
            color=color,
            linestyle="-",
            linewidth=2.0,
            marker=marker,
            markevery=4,
            markersize=4.5,
            markeredgecolor="black",
            markeredgewidth=0.4,
            label=cfg["label"] if solid.sum() >= 2 else "_nolegend_",
            zorder=3,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()  # tighter certificate to the right
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    _style_axes(ax)
    leg = ax.legend(loc="upper left", frameon=True, fontsize=10)
    leg.get_frame().set_linewidth(1.0)
    fig.tight_layout()
    return fig


def plot_gp_posterior_and_marginals(
    run_path,
    lookup_path,
    steps=100,
    n_lambda=20,
    n_tau=20,
    ax=None,
    eps=1e-6,
    # "std" (posterior mean +/- 1 sigma) or "ucb" (the actual acquisition's confidence rule)
    band="std",
    # only "tight_biased_ucb" is supported; only used when band="ucb"
    acquisition="tight_biased_ucb",
    delta=0.05,
    prior_variance=1000
):
    with open(run_path) as f:
        run = json.load(f)

    lut = (
        pd.read_json(lookup_path)
        .set_index("idx")
        .sort_index()
    )
    expected_grid_size = n_lambda * n_tau

    if len(lut) != expected_grid_size:
        raise ValueError(
            f"Lookup table has {len(lut)} rows, "
            f"but n_lambda * n_tau = {expected_grid_size}. "
            "Check the grid resolution or lookup file."
        )

    param_space = lut[
        ["lambda", "tau", "nu"]
    ].to_numpy(dtype=float)

    param_space_log10 = np.log10(param_space)

    lambda_vals = np.log10(
        np.sort(lut["lambda"].unique())
    )

    tau_vals = np.log10(
        np.sort(lut["tau"].unique())
    )

    n_steps = min(
        steps,
        len(run["idx_history"]),
        len(run["obs_history"]),
        len(run["variance_history"]),
    )
    idx_history = np.asarray(
        run["idx_history"][:n_steps],
        dtype=int,
    )
    obs_history = np.asarray(
        run["obs_history"][:n_steps],
        dtype=float,
    )
    variance_history = np.asarray(
        run["variance_history"][:n_steps],
        dtype=float,
    )

    accuracy_history = np.asarray(
        run.get("accuracy_history", [])[:n_steps],
        dtype=float,
    )
    kernel = C(prior_variance) * RBF(length_scale=1.0)
    surrogate = GPSurrogateModel(
        grid=param_space_log10,
        kernel=kernel,
        seed=run["meta"]["seed"],
    )
    surrogate.fit(
        idx_history,
        obs_history,
        variance_estimates=variance_history,
    )
    mu, std = surrogate.predict(
        param_space_log10,
        return_std=True,
    )
    # GP operates in -loss space.
    loss_mean = -mu
    loss_mean_grid = loss_mean.reshape(
        n_lambda,
        n_tau,
    )
    std_grid = std.reshape(
        n_lambda,
        n_tau,
    )

    true_loss_grid = (
        lut["loss"]
        .to_numpy(dtype=float)
        .reshape(n_lambda, n_tau)
    )

    if band == "ucb":
        sqrt_beta = np.sqrt(confidence_beta(n_steps, len(param_space_log10), delta))

        if acquisition == "tight_biased_ucb":
            b_hat = np.abs(accuracy_history)
            K_trans = surrogate.gp.kernel_(
                surrogate.gp.X_train_, param_space_log10)
            w = cho_solve((surrogate.gp.L_, True), K_trans)
            bias_pen = (b_hat[:, None] * np.abs(w)).sum(axis=0)
            ucb_utility = mu + sqrt_beta * std + bias_pen
            lcb_utility = mu - sqrt_beta * std - bias_pen
        else:
            raise ValueError(f"Unknown acquisition: {acquisition!r}")

        loss_upper_grid = (-lcb_utility).reshape(n_lambda, n_tau)
        loss_lower_grid = (-ucb_utility).reshape(n_lambda, n_tau)

    x_history = np.asarray(
        run["x_history"][:n_steps],
        dtype=float,
    )

    lcb_idx_history_raw = run.get("lcb_idx_history", [])[:n_steps]
    valid_positions = [i for i, v in enumerate(
        lcb_idx_history_raw) if v is not None]

    if not valid_positions:
        raise ValueError(
            f"No valid lcb_idx_history entries found within the first {n_steps} steps "
            "(is this an acquisition function that doesn't track LCB, e.g. random search?)."
        )

    lcb_idx = int(lcb_idx_history_raw[valid_positions[-1]])
    lcb_final = param_space_log10[lcb_idx]

    row_idx, col_idx = divmod(
        lcb_idx,
        n_tau,
    )

    true_best_idx = lut["loss"].idxmin()

    true_best = np.log10(
        lut.loc[
            true_best_idx,
            ["lambda", "tau"],
        ].to_numpy(dtype=float)
    )
    loss_mean_grid_plot = np.maximum(
        loss_mean_grid,
        eps,
    )

    true_loss_grid_plot = np.maximum(
        true_loss_grid,
        eps,
    )

    loss_vmin = loss_mean_grid_plot.min()
    loss_vmax = loss_mean_grid_plot.max()

    loss_norm = LogNorm(
        vmin=loss_vmin,
        vmax=loss_vmax,
    )

    axes = np.asarray(ax).ravel()
    if len(axes) != 4:
        raise ValueError("`ax` must contain exactly four matplotlib axes.")
    fig = axes[0].figure
    ax_mean, ax_std, ax_lambda, ax_tau = axes

    pcm = ax_mean.pcolormesh(
        tau_vals,
        lambda_vals,
        loss_mean_grid_plot,
        shading="auto",
        cmap="viridis",
        norm=loss_norm,
    )

    cbar = fig.colorbar(
        pcm,
        ax=ax_mean,
        pad=0.03,
        fraction=0.05,
    )
    cbar.set_label("Posterior mean")

    pcm = ax_std.pcolormesh(
        tau_vals,
        lambda_vals,
        std_grid,
        shading="auto",
        cmap="magma",
    )

    cbar = fig.colorbar(
        pcm,
        ax=ax_std,
        pad=0.03,
        fraction=0.05,
    )
    cbar.set_label("Posterior std")

    _, first_visit, visit_counts = np.unique(
        idx_history,
        return_index=True,
        return_counts=True,
    )
    queried_points = x_history[first_visit]
    for heat_ax in [ax_mean, ax_std]:

        heat_ax.scatter(
            queried_points[:, 1],
            queried_points[:, 0],
            s=10,  # fixed circle size
            facecolor="none",
            edgecolor="white",
            linewidths=0.8 + 0.4 * np.log2(visit_counts),
            label="queried points (thickness ∝ log visits)",
        )

        heat_ax.scatter(
            lcb_final[1],
            lcb_final[0],
            marker="*",
            s=180,
            color="red",
            edgecolor="black",
            linewidth=0.8,
            label="UCB pick",
            zorder=5,
        )

        heat_ax.scatter(
            true_best[1],
            true_best[0],
            marker="D",
            s=70,
            color="lime",
            edgecolor="black",
            linewidth=0.8,
            label="true optimum",
            zorder=5,
        )

    ax_mean.legend(
        fontsize=8,
        loc="upper left",
    )
    mean_slice = loss_mean_grid[:, col_idx]
    true_slice = true_loss_grid[:, col_idx]

    if band == "ucb":
        lower = np.maximum(loss_lower_grid[:, col_idx], eps)
        upper = np.maximum(loss_upper_grid[:, col_idx], eps)
        band_label = "[LCB, UCB]"
    else:
        std_slice = std_grid[:, col_idx]
        lower = np.maximum(mean_slice - std_slice, eps)
        upper = np.maximum(mean_slice + std_slice, eps)
        band_label = r"posterior $\pm 1\sigma$"

    ax_lambda.plot(
        lambda_vals,
        np.maximum(mean_slice, eps),
        color="C0",
        linewidth=2,
        label="posterior mean",
    )

    ax_lambda.fill_between(
        lambda_vals,
        lower,
        upper,
        color="C0",
        alpha=0.25,
        label=band_label,
    )

    ax_lambda.plot(
        lambda_vals,
        np.maximum(true_slice, eps),
        color="k",
        linestyle="--",
        linewidth=1.5,
        label="true loss",
    )

    ax_lambda.axvline(
        lcb_final[0],
        color="red",
        linestyle=":",
        linewidth=1.4,
        label="UCB pick",
    )

    ax_lambda.axvline(
        true_best[0],
        color="lime",
        linestyle=":",
        linewidth=1.4,
        label="true optimum",
    )

    ax_lambda.set_yscale("log")

    ax_lambda.set_xlabel(
        r"$\log_{10}(\lambda)$"
    )

    ax_lambda.set_ylabel(
        "Loss"
    )

    ax_lambda.set_title(
        fr"Slice over $\lambda$ "
        fr"(at $\log_{{10}}\tau={tau_vals[col_idx]:.2f}$)"
    )

    ax_lambda.legend(
        fontsize=8,
    )
    mean_slice = loss_mean_grid[row_idx, :]
    true_slice = true_loss_grid[row_idx, :]

    if band == "ucb":
        lower = np.maximum(loss_lower_grid[row_idx, :], eps)
        upper = np.maximum(loss_upper_grid[row_idx, :], eps)
        band_label = f"[LCB, UCB]"
    else:
        std_slice = std_grid[row_idx, :]
        lower = np.maximum(mean_slice - std_slice, eps)
        upper = np.maximum(mean_slice + std_slice, eps)
        band_label = r"posterior $\pm 1\sigma$"

    ax_tau.plot(
        tau_vals,
        np.maximum(mean_slice, eps),
        color="C0",
        linewidth=2,
        label="posterior mean",
    )

    ax_tau.fill_between(
        tau_vals,
        lower,
        upper,
        color="C0",
        alpha=0.25,
        label=band_label,
    )

    ax_tau.plot(
        tau_vals,
        np.maximum(true_slice, eps),
        color="k",
        linestyle="--",
        linewidth=1.5,
        label="true loss",
    )

    ax_tau.axvline(
        lcb_final[1],
        color="red",
        linestyle=":",
        linewidth=1.4,
        label="UCB pick",
    )

    ax_tau.axvline(
        true_best[1],
        color="lime",
        linestyle=":",
        linewidth=1.4,
        label="true optimum",
    )

    # ax_tau.set_yscale("log")

    ax_tau.set_xlabel(
        r"$\log_{10}(\tau)$"
    )

    ax_tau.set_ylabel(
        "Loss"
    )

    ax_tau.set_title(
        fr"Slice over $\tau$ "
        fr"(at $\log_{{10}}\lambda={lambda_vals[row_idx]:.2f}$)"
    )

    ax_tau.legend(
        fontsize=8,
    )

    fig.tight_layout()

    return fig
