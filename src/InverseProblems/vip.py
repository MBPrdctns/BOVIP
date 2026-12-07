"""Variational inverse problem: data term 0.5 ||A x - y||^2 plus regularizers, and the L-BFGS inner
solver that stops once the a-posteriori bound on ||x - x*||_1 reaches the requested accuracy."""

from src.InverseProblems.bip import BIP
from scipy.optimize import minimize
from itertools import islice
import numpy as np
from scipy.sparse.linalg import svds, eigsh
from src.InverseProblems.regularizer import operator_convexity


class VariationalInverseProblem:
    def __init__(self, bip: BIP, regularizers=None, parameter_grid=None, inner_solver='lbfgs', L=None, mu=None):
        self.bip = bip
        self.regularizers = regularizers
        self.name = bip.name
        self.parameter_grid = parameter_grid
        self.inner_solver = inner_solver
        self.L = L
        self.mu = mu
        self.meta = {"bip": bip.meta, "regularizer": [
            reg.meta for reg in regularizers], "inner_solver": self.inner_solver}
        self._bip_L, self._bip_mu = operator_convexity(self.bip.A)

    def evaluate(self, x, y):
        f = 0.5 * self.bip.distance_obs(self.bip.forward_model(x), y)**2
        for reg in self.regularizers:
            f += reg.evaluate(x)
        return f

    def gradient(self, x, y):
        g = self.bip.Jacobian(x).T @ (self.bip.forward_model(x) - y)
        for reg in self.regularizers:
            g += reg.gradient(x)
        return g

    def solve(self, y, x0=None, accuracy=10**-3, x0tol=None, method="lbfgs"):
        """Solve the inner (lower-level) problem min_x f(x) = 0.5 ||F(x) - y||^2 + sum of regularizers
        with L-BFGS until the a-posteriori bound guarantees ||x - x*||_1 <= accuracy.

        Returns (x_hat, number of L-BFGS iterations, bound sqrt(n) ||grad f(x_hat)||_2 / mu on ||x_hat - x*||_1).
        """
        if method != "lbfgs":
            raise ValueError(
                f"Unknown method {method!r}; only 'lbfgs' is supported so far.")
        if not (self.mu > 0):
            raise ValueError(
                f"self.mu={self.mu!r} is not a positive number; the lbfgs stopping "
                "criterion divides by it. Call update_convexity_parameters() with a "
                "valid (strongly convex) setup before solve()."
            )
        if x0 is None:
            x0 = np.zeros(self.bip.A.shape[1])

        def fun(x): return self.evaluate(x, y)
        def grad(x): return self.gradient(x, y)

        def callback(xk):
            gk = grad(xk)
            if np.linalg.norm(gk)/self.mu <= accuracy / np.sqrt(len(x0)):
                raise StopIteration
        res = minimize(fun=fun, x0=x0, jac=grad, method="L-BFGS-B",
                       options={"ftol": 0, "gtol": 0, "maxiter": 25000}, callback=callback)
        if res.status != 99:
            print(
                f"Warning: L-BFGS-B did not converge to the desired accuracy. Status: {res.status}, message: {res.message}")
        final_grad_norm = np.linalg.norm(grad(res.x))
        measured_bias = np.sqrt(len(x0)) * final_grad_norm / self.mu
        return res.x, res.nit, measured_bias

    def set_parameters(self, params: tuple):
        it = iter(params)
        for reg in self.regularizers:
            reg.set_params(tuple(islice(it, reg.param_count)))

    def update_convexity_parameters(self):
        self.L = self._bip_L
        self.mu = self._bip_mu
        for reg in self.regularizers:
            reg.update_convexity_parameters()
            self.L += reg.L
            self.mu += reg.mu
        print(f"Updated convexity parameters: L={self.L}, mu={self.mu}")
