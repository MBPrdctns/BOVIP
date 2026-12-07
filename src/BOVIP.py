"""BOVIP: Bayesian optimization of the regularization parameters of a variational inverse
problem whose inner problem is only solved approximately (biased evaluations).

BOVIP_Runner couples the two levels:
  * upper level (src/BO): a GP surrogate over the parameter grid, an acquisition function
    (GP-UCB, or the bias-aware TightBiasAwareUCB used by BOVIP) and an accuracy schedule that
    sets the requested accuracy of the inner solver at every BO step. BO_Runner runs the optimization loop
    and writes the log.
  * lower level (src/InverseProblems): the variational problem
        x_hat_lambda(y) = argmin_x 0.5 ||A x - y||^2 + R_lambda(x),
    solved with L-BFGS by VariationalInverseProblem.solve.
"""

from src.BO.runner import BO_Runner
from src.BO.acquisition import AcquisitionFunction
from src.BO.surrogate import SurrogateModel
from src.BO.accuracy_schedule import AccuracySchedule
from src.InverseProblems.vip import VariationalInverseProblem
from joblib import Parallel, delayed
import numpy as np
import json
import subprocess


class BOVIP_Runner:
    def __init__(self, vip: VariationalInverseProblem, surrogate_model: SurrogateModel, acquisition_function: AcquisitionFunction, accuracy_schedule: AccuracySchedule, N_samples=16, n_jobs=16, seed=42, run_id=None, log_path=None, noise_level=None, noise_floor=1e-3):
        self.vip = vip
        self.parameter_grid = vip.parameter_grid
        self.surrogate_model = surrogate_model
        self.acquisition_function = acquisition_function
        self.accuracy_schedule = accuracy_schedule
        self.N_samples = N_samples
        self.n_jobs = n_jobs
        self.seed = seed
        try:
            git_commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            git_commit = None
        noise_mode = "homoscedastic" if noise_level is not None else "heteroscedastic"
        self.meta = {"vip": vip.meta, "surrogate-model": surrogate_model.meta, "acquisition-function": acquisition_function.meta, "accuracy-schedule": accuracy_schedule.meta,
                     "N_samples": N_samples, "n_jobs": self.n_jobs, "seed": seed, "run_id": run_id, "noise_mode": noise_mode, "noise_level": noise_level, "noise_floor": noise_floor, "git_commit": git_commit}
        self.bo_runner = BO_Runner(surrogate_model=surrogate_model, acquisition_function=acquisition_function, accuracy_schedule=accuracy_schedule,
                                   seed=seed, log_path=log_path, meta=self.meta, noise_level=noise_level, noise_floor=noise_floor)

    def run(self, n_iterations=10, logging=True, compute_true_bias=False):
        self.meta["n_iterations"] = n_iterations
        self.bo_runner.run(objective_function=self.evaluate_upper_level,
                           n_iterations=n_iterations, logging=logging, compute_true_bias=compute_true_bias)

    def evaluate_upper_level(self, idx, accuracy, data=None, compute_true_bias=False):
        self.vip.set_parameters(self.parameter_grid[idx])
        self.vip.update_convexity_parameters()
        if data is None:
            xs, ys = self.vip.bip.sample_data(self.N_samples)
        else:
            xs, ys = data
        x0 = np.zeros_like(xs[0])
        results = Parallel(n_jobs=self.n_jobs, prefer="processes")(
            delayed(self.vip.solve)(y, x0=x0, accuracy=accuracy, method="lbfgs") for y in ys
        )

        x_hats, n_iters, measured_biases = zip(*results)
        x_hats = np.vstack(x_hats)
        n_iters = np.sum(n_iters)
        measured_bias = max(measured_biases)
        # bias = np.mean(np.sqrt(res))
        losses = np.linalg.norm(x_hats - xs, axis=1, ord=1)
        variance_estimate = losses.var() / len(losses)
        loss_avg = np.mean(losses)
        true_bias = None
        if compute_true_bias:
            x_hats_high_accuracy, _, _ = zip(*Parallel(n_jobs=self.n_jobs, prefer="processes")(
                delayed(self.vip.solve)(y, x0=x0, accuracy=1e-8, method="lbfgs") for y in ys
            ))
            x_hats_high_accuracy = np.vstack(x_hats_high_accuracy)
            true_biases = np.linalg.norm(
                x_hats-x_hats_high_accuracy, axis=1, ord=1)
            true_bias = np.mean(true_biases)
        return -loss_avg, variance_estimate, n_iters, measured_bias, true_bias
