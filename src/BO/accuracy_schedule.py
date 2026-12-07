"""Accuracy schedules: the inner-solver accuracy requested at each BO step (fixed, polynomially
decaying, or tied to the GP's exploration term)."""
from abc import ABC, abstractmethod
import numpy as np
from src.BO.acquisition import confidence_beta


class AccuracySchedule(ABC):
    @abstractmethod
    def get_accuracy(self, step: int, X=None) -> float:
        """Returns the accuracy of the inner solver for the given optimization step."""
        pass


class FixedAccuracySchedule(AccuracySchedule):
    def __init__(self, tol: float):
        self.name = "FixedAccuracy"
        self.tol = tol
        self.meta = {"name": self.name, "tol": self.tol}

    def get_accuracy(self, step: int, X=None) -> float:
        return self.tol


class PolynomialBiasSchedule:
    """Requested accuracy b_max / (t + 1)^p at BO step t (counted from 0).

    b_min and T are only recorded in `meta` (they were part of the run settings);
    they do not change the schedule.
    """

    def __init__(self, b_min=1e-8, b_max=1, T=1000, p=1, warmup=None):
        self.name = "PolynomialSchedule"
        self.warmup = warmup
        self.b_max = b_max
        self.p = p
        self.meta = {"name": self.name, "b_min": b_min,
                     "b_max": b_max, "T": T, "p": p, "warmup": warmup}

    def get_accuracy(self, iteration, X=None):
        if self.warmup is not None:
            if iteration < self.warmup:
                return self.b_max
        return self.b_max/(iteration+1)**self.p


class ExplorationTiedBiasSchedule(AccuracySchedule):
    """
    sets the requested accuracy to be proportional to the GP's exploration term (sqrt(beta) * sigma(x)).
    """

    def __init__(self, model, grid_size, delta=0.05, c=1, b_min=0):
        self.model = model
        self.grid_size = grid_size
        self.delta = delta
        self.c = c
        self.b_min = b_min
        self.name = "ExplorationTiedBias"
        self.meta = {"name": self.name, "c": c, "b_min": b_min, "delta": delta}

    def compute_beta(self, step):
        return confidence_beta(step, self.grid_size, self.delta)

    def get_accuracy(self, step, X=None):
        _, sigma = self.model.predict(
            np.asarray(X).reshape(1, -1), return_std=True)
        beta = self.compute_beta(step + 1)
        return max(self.c * np.sqrt(beta) * sigma[0], self.b_min)
