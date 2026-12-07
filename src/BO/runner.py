"""Bayesian Optimization loop: at each step selects a grid point according to the acquisition function, 
requests an accuracy from the schedule, evaluates the objective, refits the GP surrogate and records the history."""
from src.BO.acquisition import AcquisitionFunction
from src.BO.surrogate import SurrogateModel, GPSurrogateModel
from src.BO.accuracy_schedule import AccuracySchedule
import numpy as np
import json
from pathlib import Path
from src.utils.json_utils import to_serializable


class BO_Runner:
    def __init__(self, surrogate_model: SurrogateModel, acquisition_function: AcquisitionFunction, accuracy_schedule: AccuracySchedule, seed=42, meta=None, log_path="", noise_level=None, noise_floor=1e-3):
        self.grid = surrogate_model.grid
        self.surrogate_model = surrogate_model
        self.acquisition_function = acquisition_function
        self.accuracy_schedule = accuracy_schedule
        self.idx_history = []
        self.x_history = []
        self.obs_history = []
        self.variance_history = []
        self.accuracy_history = []
        self.requested_accuracy_history = []
        self.best_point_history = []
        self.best_idx_history = []
        self.cost_history = []
        self.certificate_history = []
        self.lcb_idx_history = []
        self.ucb_idx_history = []
        self.lcb_value_history = []
        self.ucb_value_history = []
        self.true_bias_history = []
        self.rng = np.random.default_rng(seed=seed)
        self.meta = meta
        self.log_path = Path(log_path)
        self.noise_level = noise_level
        self.noise_floor = noise_floor

    def run(self, objective_function, n_iterations=10, logging=False, tb=None, compute_true_bias=False):
        for step in range(n_iterations):
            if step == 0:
                idx = self.rng.integers(len(self.grid))
            else:
                idx = self.acquisition_function.select(
                    step=step, accuracy_history=self.accuracy_history, noise_std=np.sqrt(self.variance_history))
            X = self.grid[idx]
            requested_accuracy = self.accuracy_schedule.get_accuracy(step, X)
            obs, variance_estimate, cost, measured_bias, true_bias = objective_function(
                idx, requested_accuracy, compute_true_bias=compute_true_bias)
            if self.noise_level is not None:
                variance_estimate = self.noise_level
            else:
                variance_estimate = max(variance_estimate, self.noise_floor)
            certificate = self.acquisition_function.get_certificate()
            ucb_idx = self.acquisition_function.get_ucb_idx()
            lcb_idx = self.acquisition_function.get_lcb_idx()
            ucb_value = self.acquisition_function.get_ucb_value()
            lcb_value = self.acquisition_function.get_lcb_value()

            print(
                f"Step {step}: idx={idx}, X={X}, obs={obs}, measured_accuracy={measured_bias}, variance_estimate={variance_estimate}")
            self.update(idx, X, obs, measured_bias, true_bias, requested_accuracy,
                        variance_estimate, cost, certificate, lcb_idx, ucb_idx, lcb_value, ucb_value)
            self.surrogate_model.fit(np.array(self.idx_history), np.array(
                self.obs_history), variance_estimates=np.array(self.variance_history))
            if (step % 10 == 0) and logging:
                self.logging()
        if logging:
            self.logging()

    def update(self, idx, X, obs, accuracy, true_bias,  requested_accuracy, variance_estimate, cost, certificate, lcb_idx, ucb_idx, lcb_value, ucb_value):
        self.idx_history.append(idx)
        self.x_history.append(X)
        self.obs_history.append(obs)
        self.accuracy_history.append(accuracy)
        self.true_bias_history.append(true_bias)
        self.requested_accuracy_history.append(requested_accuracy)
        self.variance_history.append(variance_estimate)
        self.best_point_history.append(self.current_best()[0])
        self.best_idx_history.append(self.current_best()[1])
        self.cost_history.append(cost)
        self.certificate_history.append(certificate)
        self.lcb_idx_history.append(lcb_idx)
        self.ucb_idx_history.append(ucb_idx)
        self.lcb_value_history.append(lcb_value)
        self.ucb_value_history.append(ucb_value)
        # self.bias_history.append(bias)

    def current_best(self):
        best_idx = self.surrogate_model.current_best()
        return self.grid[best_idx], best_idx

    def logging(self):
        result = {
            "meta": to_serializable(self.meta),
            # "grid": np.asarray(self.grid).tolist(),
            "idx_history":        list(map(int,   self.idx_history)),
            "x_history":          [np.asarray(x).tolist() for x in self.x_history],
            "obs_history":        list(map(float, self.obs_history)),
            "accuracy_history":   list(map(float, self.accuracy_history)),
            "requested_accuracy_history": list(map(float, self.requested_accuracy_history)),
            "variance_history":   list(map(float, self.variance_history)),
            "best_point_history": [np.asarray(p).tolist() for p in self.best_point_history],
            "best_idx_history": [np.asarray(p).tolist() for p in self.best_idx_history],
            "cost_history": list(map(float, self.cost_history)),
            "certificate_history": [None if c is None else float(c) for c in self.certificate_history],
            "lcb_idx_history": [None if c is None else int(c) for c in self.lcb_idx_history],
            "ucb_idx_history": [None if c is None else int(c) for c in self.ucb_idx_history],
            "lcb_value_history": [None if c is None else float(c) for c in self.lcb_value_history],
            "ucb_value_history": [None if c is None else float(c) for c in self.ucb_value_history],
            "true_bias_history": [None if c is None else float(c) for c in self.true_bias_history]
            # "bias_history": list(map(float, self.bias_history)),
        }
        tmp = self.log_path.with_suffix(self.log_path.suffix + ".tmp")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "w") as f:
            json.dump(result, f)
        tmp.replace(self.log_path)
