"""CT experiment: one BO run (one acquisition function, accuracy schedule and seed) that tunes the
Tikhonov and smoothed-TV weights for reconstructing randomized Shepp-Logan phantoms from parallel-beam
CT data. The defaults are the settings of the paper (128x128 pixels, 100 angles, 100 rays, 400
iterations). Writes one JSON log per run."""
import numpy as np
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from src.BO.surrogate import GPSurrogateModel
from src.BO.acquisition import GP_UCB_AcquisitionFunction, TightBiasAwareUCB_AcquisitionFunction
from src.BO.accuracy_schedule import FixedAccuracySchedule, PolynomialBiasSchedule, ExplorationTiedBiasSchedule
from src.BOVIP import BOVIP_Runner
from src.problems import ct_problem, CT_GRID
import argparse
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from joblib import Parallel, delayed

ACQUISITIONS = ["ucb", "tight_biased_ucb"]
SCHEDULES = ["fixed-1e-2", "fixed-1e1", "fixed-1e3", "polynomial_p=1", "polynomial_p=2", "exploration_tied-0.01"]


def build_acquisition(name, surrogate, delta=0.05):
    if name == "ucb":
        return GP_UCB_AcquisitionFunction(model=surrogate, delta=delta)
    if name == "tight_biased_ucb":
        return TightBiasAwareUCB_AcquisitionFunction(model=surrogate, delta=delta)
    raise ValueError(f"Unknown acquisition: {name!r}")


def build_schedule(name, surrogate_model=None, grid_size=None, b_max=1000):
    if name == "fixed-1e3":
        return FixedAccuracySchedule(1e3)
    if name == "fixed-1e1":
        return FixedAccuracySchedule(1e1)
    if name == "fixed-1e-2":
        return FixedAccuracySchedule(1e-2)
    if name == "polynomial_p=1":
        return PolynomialBiasSchedule(b_max=b_max, T=400, p=1)
    if name == "polynomial_p=2":
        return PolynomialBiasSchedule(b_max=b_max, T=400, p=2)
    if name == "exploration_tied-0.01":
        return ExplorationTiedBiasSchedule(surrogate_model, grid_size=grid_size, delta=0.05, c=0.01)
    raise ValueError(f"Unknown schedule: {name!r}")


def space_filling_design(grid, n_points, seed=0):
    lo, hi = grid.min(axis=0), grid.max(axis=0)
    varying = hi > lo
    sampler = qmc.LatinHypercube(d=int(varying.sum()), seed=seed)
    scaled = qmc.scale(sampler.random(n=n_points), lo[varying], hi[varying])
    samples = np.tile(lo, (n_points, 1))
    samples[:, varying] = scaled
    idx = [int(np.argmin(np.linalg.norm(grid - s, axis=1))) for s in samples]
    return list(dict.fromkeys(idx))


def fit_initial_kernel(vip, bip, param_space, param_space_log10, base_kernel,
                       n_points=20, accuracy=1e-8, N_samples=16, n_jobs=16, seed=0, n_restarts=5):
    """
    Solves n_points space-filling grid points at high accuracy, then fits
    kernel hyperparameters (C, length_scale) via marginal-likelihood
    optimization. Returns the fitted kernel, ready for GPSurrogateModel.
    With n_points=0 (the paper runs) the base kernel is returned unchanged.
    """

    if n_points == 0:
        return base_kernel, [], [], [], [], []

    warm_idx = space_filling_design(param_space_log10, n_points=n_points, seed=seed)
    obs, var, measured_bias, cost = [], [], [], []
    for idx in warm_idx:
        vip.set_parameters(tuple(param_space[idx]))
        vip.update_convexity_parameters()
        xs, ys = bip.sample_data(N_samples)
        x0 = np.zeros_like(xs[0])
        results = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(vip.solve)(y, x0=x0, accuracy=accuracy, method="lbfgs") for y in ys
        )
        x_hats, n_iters, biases = zip(*results)
        losses = np.linalg.norm(np.vstack(x_hats) - xs, axis=1, ord=1)
        obs.append(-losses.mean())
        var.append(losses.var() / len(losses))
        measured_bias.append(max(biases))
        cost.append(np.sum(n_iters))

    warm_gp = GaussianProcessRegressor(
        kernel=base_kernel, alpha=np.array(var), normalize_y=False,
        random_state=seed, optimizer="fmin_l_bfgs_b", n_restarts_optimizer=n_restarts,
    )
    warm_gp.fit(param_space_log10[warm_idx], np.array(obs))
    print(f"Optimized kernel: {warm_gp.kernel_}")
    return warm_gp.kernel_, warm_idx, obs, var, measured_bias, cost


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_rays",     default=100, type=int, help="Number of parallel rays per angle")
    parser.add_argument("--num_angles",   default=100, type=int, help="Number of projection angles")
    parser.add_argument("--n_pixels",     default=128, type=int, help="Image size (n_pixels x n_pixels)")
    parser.add_argument("--prior_var",    default=1500.0, type=float,
                        help="Prior standard deviation of the GP surrogate (the kernel amplitude is prior_var**2)")
    parser.add_argument("--length_scale", default=[2.0, 2.0, 1.0], type=float, nargs=3,
                        help="Length scales of the GP surrogate (log10 lambda, log10 tau, log10 nu)")
    parser.add_argument("--b_max",        default=1000, type=int, help="Initial requested accuracy of the polynomial schedules")
    parser.add_argument("--acq",          required=True, choices=ACQUISITIONS)
    parser.add_argument("--schedule",     required=True, choices=SCHEDULES)
    parser.add_argument("--seed",         required=True, type=int)
    parser.add_argument("--n_iterations", default=400,   type=int)
    parser.add_argument("--n_samples",    default=16,    type=int)
    parser.add_argument("--n_jobs",       default=16,    type=int,
                        help="Parallel inner solves (match --cpus-per-task in SLURM)")
    parser.add_argument("--n_warmup",     default=0,     type=int,
                        help="Grid points used to fit the kernel hyperparameters before the run (0 in the paper runs)")
    parser.add_argument("--sigma",        default=0.01,  type=float, help="Standard deviation of the measurement noise")
    parser.add_argument("--noise_level",  default=None, type=float,
                        help="If specified, use this as the noise level for the BO surrogate model (homoscedastic noise). If not specified, uses the variance estimate from the objective function (heteroscedastic noise).")
    parser.add_argument("--noise_floor",  default=1e-3, type=float,
                        help="Floor for the noise level in the BO surrogate model.")
    parser.add_argument("--output_dir",   default="results/shepp-logan/shepp_logan_final")
    args = parser.parse_args()

    param_space = CT_GRID
    param_space_log10 = np.log10(param_space)
    bip, vip = ct_problem(seed=args.seed, n=args.n_pixels, num_rays=args.num_rays,
                          num_angles=args.num_angles, sigma=args.sigma, grid=param_space)
    n_iters = args.n_iterations
    kernel = C(args.prior_var**2, constant_value_bounds=(1e-2, 1e9)) * RBF(
        length_scale=args.length_scale,
        length_scale_bounds=(1e-3, 1e4),
    )
    fitted_kernel, warm_idx, warm_obs, warm_var, warm_bias, warm_cost = fit_initial_kernel(
        vip, bip, param_space, param_space_log10, base_kernel=kernel,
        n_points=args.n_warmup, accuracy=1e-8, N_samples=args.n_samples,
        n_jobs=args.n_jobs, seed=args.seed)
    surrogate_model = GPSurrogateModel(grid=param_space_log10, kernel=fitted_kernel, seed=args.seed)
    acquisition_function = build_acquisition(args.acq, surrogate=surrogate_model, delta=0.05)
    bip.sample_data(1)
    accuracy_schedule = build_schedule(args.schedule, surrogate_model=surrogate_model,
                                       grid_size=len(param_space_log10), b_max=args.b_max)
    log_path = f"{args.output_dir}/{args.acq}_{args.schedule}_seed{args.seed:03d}.json"
    bovip = BOVIP_Runner(vip=vip, surrogate_model=surrogate_model, acquisition_function=acquisition_function, accuracy_schedule=accuracy_schedule, log_path=log_path, N_samples=args.n_samples, n_jobs=args.n_jobs, seed=args.seed, noise_level=args.noise_level, noise_floor=args.noise_floor)

    for idx, obs, var, bias, cost in zip(warm_idx, warm_obs, warm_var, warm_bias, warm_cost):
        bovip.bo_runner.update(idx, param_space_log10[idx], obs, bias, None, 1e-8, var, cost,
                               None, None, None, None, None)

    if len(warm_idx) > 0:
        bovip.bo_runner.surrogate_model.fit(
            np.array(warm_idx),
            np.array(warm_obs),
            variance_estimates=np.array(warm_var)
        )

    bovip.run(n_iterations=n_iters, compute_true_bias=False, logging=True)
