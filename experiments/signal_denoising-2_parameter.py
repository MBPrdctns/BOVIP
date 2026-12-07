"""Signal-denoising experiment: one BO run (one acquisition function, accuracy schedule and seed) that
tunes the weights of a Tikhonov term and a smoothed-TV term for denoising 1D box signals. Writes one JSON log per run."""
import numpy as np
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from src.BO.surrogate import GPSurrogateModel
from src.BO.acquisition import GP_UCB_AcquisitionFunction, TightBiasAwareUCB_AcquisitionFunction
from src.BO.accuracy_schedule import FixedAccuracySchedule, PolynomialBiasSchedule
from src.BOVIP import BOVIP_Runner
from src.problems import signal_denoising_problem, DENOISING_GRID
import argparse

ACQUISITIONS = ["ucb", "tight_biased_ucb"]
SCHEDULES = ["fixed-10", "fixed-1e-4", "fixed-1e-8",
             "polynomial_p=1_bmax=10", "polynomial_p=2_bmax=10"]


def build_acquisition(name, surrogate, delta=0.05):
    if name == "ucb":
        return GP_UCB_AcquisitionFunction(model=surrogate, delta=delta)
    if name == "tight_biased_ucb":
        return TightBiasAwareUCB_AcquisitionFunction(model=surrogate, delta=delta)
    raise ValueError(f"Unknown acquisition: {name!r}")


def build_schedule(name, n_iterations):
    if name == "fixed-10":
        return FixedAccuracySchedule(tol=10)
    if name == "fixed-1e-4":
        return FixedAccuracySchedule(tol=1e-4)
    if name == "fixed-1e-8":
        return FixedAccuracySchedule(tol=1e-8)
    if name == "polynomial_p=1_bmax=10":
        return PolynomialBiasSchedule(b_min=None, b_max=10, T=n_iterations, p=1)
    if name == "polynomial_p=2_bmax=10":
        return PolynomialBiasSchedule(b_min=None, b_max=10, T=n_iterations, p=2)
    raise ValueError(f"Unknown schedule: {name!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--acq",          required=True, choices=ACQUISITIONS)
    parser.add_argument("--schedule",     required=True, choices=SCHEDULES)
    parser.add_argument("--seed",         required=True, type=int)
    parser.add_argument("--n_iterations", default=20,   type=int)
    parser.add_argument("--n_samples",    default=16,    type=int)
    parser.add_argument("--n_jobs",       default=16,    type=int,
                        help="Parallel inner solves (match --cpus-per-task in SLURM)")
    parser.add_argument("--grid_size",    default=256,   type=int)
    parser.add_argument("--sigma",        default=np.sqrt(1/1000),   type=float,
                        help="Standard deviation of the measurement noise")
    parser.add_argument("--noise_level",  default=None, type=float,
                        help="If specified, use this as the noise level for the BO surrogate model (homoscedastic noise). If not specified, uses the variance estimate from the objective function (heteroscedastic noise).")
    parser.add_argument("--noise_floor",  default=1e-3, type=float,
                        help="Floor for the noise level in the BO surrogate model.")
    parser.add_argument("--output_dir",   default="results/signal_denoising")
    args = parser.parse_args()

    kernel = C(1000.0) * RBF(length_scale=1.0)
    param_space = DENOISING_GRID
    param_space_log10 = np.log10(param_space)
    n_iters = args.n_iterations

    bip, vip = signal_denoising_problem(seed=args.seed, n=args.grid_size, sigma=args.sigma, grid=param_space)
    surrogate_model = GPSurrogateModel(
        grid=param_space_log10, kernel=kernel, seed=args.seed)
    acquisition_function = build_acquisition(
        args.acq, surrogate=surrogate_model, delta=0.05)
    accuracy_schedule = build_schedule(args.schedule, n_iters)
    log_path = f"{args.output_dir}/{args.acq}_{args.schedule}_seed{args.seed:03d}.json"
    bovip = BOVIP_Runner(vip=vip, surrogate_model=surrogate_model, acquisition_function=acquisition_function, accuracy_schedule=accuracy_schedule,
                         log_path=log_path, N_samples=args.n_samples, n_jobs=args.n_jobs, seed=args.seed, noise_level=args.noise_level, noise_floor=args.noise_floor)
    bovip.run(n_iterations=n_iters, compute_true_bias=True, logging=True)
