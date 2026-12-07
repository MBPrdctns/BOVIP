import numpy as np
from itertools import islice
from abc import ABC, abstractmethod
from scipy.sparse import issparse
from scipy.sparse.linalg import svds, eigsh


class Regularizer(ABC):
    """Abstract base class for regularizers."""
    @abstractmethod
    def evaluate(self, x):
        """Evaluates the regularizer at x."""
        pass

    @abstractmethod
    def gradient(self, x):
        """Computes the gradient of the regularizer at x."""
        pass

    @abstractmethod
    def set_params(self, params):
        """Sets the regularizer parameters."""
        pass


class TikhonovRegularizer(Regularizer):
    def __init__(self, S, lam=1.0):
        """
        Tikhonov regularization function with operator S.
        """
        self.name = "Tikhonov"
        self.S = S
        self.lam = lam
        self.param_count = 1
        self.meta = {"name": self.name}  
        self._StS = self.S.T @ self.S
        self._S_norm2, self._STS_eig_min = operator_convexity(self.S)

    def evaluate(self, x):
        Sx = self.S @ x
        return 0.5 * self.lam * Sx.T @ Sx  

    def gradient(self, x):
        return self.lam * self._StS @ x 

    def set_params(self, params: tuple):
        if len(params) != self.param_count:
            raise ValueError(
                f"Expected {self.param_count} parameters, got {len(params)}")
        self.lam = params[0]

    def update_convexity_parameters(self):
        self.L = self.lam * self._S_norm2
        self.mu = self.lam * self._STS_eig_min


class SmoothTVRegularizer(Regularizer):
    def __init__(self, D, data_format="1D", tau=1.0, nu=1e-3):
        """
        Smoothed TV regularization with difference operator D.
        """
        self.name = "TV"
        self.D = D
        self.data_format = data_format
        self.tau = tau
        self.nu = nu
        self.param_count = 2
        self.meta = {"name": self.name} 
        self._D_norm2 = np.linalg.norm(self.D, ord=2)**2

    def evaluate(self, x):
        if self.data_format == "2D":
            x = x.reshape(int(np.sqrt(x.shape[0])), int(
                np.sqrt(x.shape[0], order='F')))
            Dx = self.D @ x
            Dx = Dx[:, :-1]
            xDt = x @ self.D.T
            xDt = xDt[:-1, :]
            den = np.sqrt(Dx**2 + xDt**2 + self.nu**2)
            return self.tau * np.sum(den)
        Dx = self.D @ x
        den = np.sqrt(Dx**2 + self.nu**2)
        return self.tau * np.sum(den)

    def gradient(self, x):
        if self.data_format == "2D":
            n = int(np.sqrt(x.size))
            X = x.reshape((n, n), order="F")

            Dx = self.D @ X         
            Dy = X @ self.D.T      

            Dx_i = Dx[:, :-1]      
            Dy_i = Dy[:-1, :]    

            den = np.sqrt(Dx_i**2 + Dy_i**2 + self.nu**2)

            px = Dx_i / den        
            py = Dy_i / den      

            # Pad back to match adjoint operators
            px_full = np.zeros_like(Dx)  
            px_full[:, :-1] = px

            py_full = np.zeros_like(Dy)   
            py_full[:-1, :] = py

            grad = self.tau * (self.D.T @ px_full + py_full @ self.D) 

            return grad.reshape(-1, order="F")

        Dx = self.D @ x
        den = np.sqrt(Dx**2 + self.nu**2)
        return self.tau * (self.D.T @ (Dx / den))

    def set_tau(self, tau):
        self.tau = tau

    def set_nu(self, nu):
        self.nu = nu

    def set_params(self, params: tuple):
        if len(params) != self.param_count:
            raise ValueError(
                f"Expected {self.param_count} parameters, got {len(params)}")
        self.tau, self.nu = params

    def update_convexity_parameters(self):
        if self.data_format == "2D":
            self.L = 2 * self.tau / self.nu * self._D_norm2
        if self.data_format == "1D":
            self.L = self.tau / self.nu * self._D_norm2
        self.mu = 0.0


def difference_operator(n):
    D = np.zeros((n-1, n))
    idx = np.arange(n-1)
    D[idx, idx] = -1
    D[idx, idx + 1] = 1
    return D


def operator_convexity(A):
    """(L, mu) = (largest, smallest) eigenvalue of A.T @ A, without forming
    that matrix densely. Works for both sparse and dense A."""
    if issparse(A):
        smax = svds(A, k=1, return_singular_vectors=False)[0]
        L = float(smax**2)
        if A.shape[0] < A.shape[1]:
            mu = 0.0
        else:
            AtA = (A.T @ A).tocsc()
            mu = float(eigsh(AtA, k=1, sigma=0, which="LM",
                       return_eigenvectors=False)[0])
        return L, mu
    L = float(np.linalg.norm(A, ord=2)**2)
    mu = float(np.linalg.eigvalsh(A.T @ A).min())
    return L, mu
