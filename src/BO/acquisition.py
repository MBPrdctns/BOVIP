"""Acquisition functions: plain GP-UCB (baseline, bias ignored) and the bias-aware GP-UCB used by BOVIP,
which widens the confidence bounds by the propagated bias bound and computes the optimality certificate."""
from src.BO.surrogate import SurrogateModel, GPSurrogateModel
import numpy as np
from abc import ABC, abstractmethod
from scipy.linalg import cho_solve
import warnings


def confidence_beta(t, grid_size, delta):
    """GP-UCB confidence parameter beta_t = 2 log(|grid| t^2 pi^2 / (6 delta))."""
    return 2 * np.log(grid_size * t**2 * np.pi**2 / (6 * delta))


class AcquisitionFunction(ABC):
    def __init__(self, model: SurrogateModel):
        self.model = model

    @abstractmethod
    def select(self):
        """Selects the next point to evaluate based on the acquisition function."""
        pass


class GP_UCB_AcquisitionFunction(AcquisitionFunction):
    """Plain GP-UCB that ignores the observation bias. LCB, UCB and the certificate are
    computed as in the bias-aware variant but without the bias term, so under biased observations
    the certificate is not a valid optimality certificate."""
    def __init__(self, model: GPSurrogateModel, delta: float):
        self.name = "GP-UCB"
        self.model = model
        self.delta = delta
        self.meta = {"name": self.name, "delta": delta}
        self.certificate = None
        self.lcb_idx = None
        self.ucb_idx = None
        self.lcb_value = None
        self.ucb_value = None

    def select(self, accuracy_history, noise_std, step):
        mu, sigma = self.model.predict(self.model.grid, return_std=True)
        beta = self.compute_beta(step + 1)
        ucb = mu + np.sqrt(beta) * sigma
        lcb = mu - np.sqrt(beta) * sigma
        self.ucb_idx = np.argmax(ucb)
        self.lcb_idx = np.argmax(lcb)
        self.ucb_value = ucb[self.ucb_idx]
        self.lcb_value = lcb[self.lcb_idx]
        self.certificate = self.ucb_value - self.lcb_value
        return self.ucb_idx

    def compute_beta(self, step):
        return confidence_beta(step, len(self.model.grid), self.delta)

    def get_certificate(self):
        return self.certificate

    def get_lcb_idx(self):
        return self.lcb_idx

    def get_ucb_idx(self):
        return self.ucb_idx

    def get_lcb_value(self):
        return self.lcb_value

    def get_ucb_value(self):
        return self.ucb_value


class TightBiasAwareUCB_AcquisitionFunction(AcquisitionFunction):
    """Bias-aware GP-UCB used by BOVIP.

    UCB and LCB at a grid point x are

        mu(x) +/- ( sqrt(beta_t) * sigma(x) + ||diag(b_hat_{1:t}) (K_t + Sigma_t)^{-1} k_{1:t}(x)||_1 ),

    where the last term is the exact worst case of the bias-propagation error
    from Theorem 3.4 over the box |b_i| <= b_hat_i of observation biases. It is
    computed per x from the GP's own regression weights. The next point
    maximizes the UCB; the certificate is max UCB - max LCB.
    """

    def __init__(self, model: GPSurrogateModel, delta: float):
        self.name = "Tight-Bias-GP-UCB"
        self.model = model
        self.delta = delta
        self.meta = {"name": self.name, "delta": delta}
        self.certificate = None
        self.lcb_idx = None
        self.ucb_idx = None
        self.lcb_value = None
        self.ucb_value = None

    def _bias_penalty(self, X_query, b_hat_history):
        """||diag(b_hat) (K_t+Sigma_t)^{-1} k_{1:t}(x)||_1, per query point."""
        gp = self.model.gp
        b_hat = np.abs(np.asarray(b_hat_history))
        if gp.X_train_ is None or b_hat.size == 0:
            return np.zeros(len(X_query))
        # shape (t, n_query) = k_{1:t}(x)
        K_trans = gp.kernel_(gp.X_train_, X_query)
        # shape (t, n_query) = (K_t+Sigma_t)^{-1} k_{1:t}(x)
        w = cho_solve((gp.L_, True), K_trans)
        return (b_hat[:, None] * np.abs(w)).sum(axis=0)

    def select(self, accuracy_history, noise_std, step, tb=None):
        mu, sigma = self.model.predict(self.model.grid, return_std=True)
        beta = self.compute_beta(step + 1)
        bias_pen = self._bias_penalty(self.model.grid, accuracy_history)

        ucb = mu + np.sqrt(beta) * sigma + bias_pen
        lcb = mu - np.sqrt(beta) * sigma - bias_pen
        acquisition_idx = np.argmax(ucb)
        certificate = np.max(ucb) - lcb[np.argmax(lcb)]

        self.lcb_idx = np.argmax(lcb)
        self.ucb_idx = acquisition_idx
        self.lcb_value = lcb[self.lcb_idx]
        self.ucb_value = ucb[acquisition_idx]
        self.certificate = certificate

        if tb is not None:
            tb.add_scalar(
                "acquisition/min_ucb_minus_selected_lcb", certificate, step)
            tb.add_scalar("acquisition/selected_ucb",
                          np.log(ucb[acquisition_idx]), step)
            tb.add_scalar("acquisition/selected_lcb",
                          np.log(lcb[acquisition_idx]), step)
            tb.add_scalar("acquisition/min_ucb", np.log(np.min(ucb)), step)
            tb.add_scalar("acquisition/beta", beta, step)

        return acquisition_idx

    def get_certificate(self):
        return self.certificate

    def get_lcb_idx(self):
        return self.lcb_idx

    def get_ucb_idx(self):
        return self.ucb_idx

    def get_lcb_value(self):
        return self.lcb_value

    def get_ucb_value(self):
        return self.ucb_value

    def compute_beta(self, step):
        return confidence_beta(step, len(self.model.grid), self.delta)
