"""GP surrogate on the discrete parameter grid (scikit-learn GaussianProcessRegressor with fixed kernel
hyperparameters and heteroscedastic noise)."""
from abc import ABC, abstractmethod
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor


class SurrogateModel(ABC):
    """Abstract base class for surrogate models."""
    @abstractmethod
    def fit(self, X, Y, alphas=None):
        """Fits the surrogate model to the data (X, Y)."""
        pass

    @abstractmethod
    def predict(self, X):
        """Predicts the output for the input X."""
        pass


class GPSurrogateModel(SurrogateModel):
    def __init__(self, grid, kernel=None, seed=42, mean_offset=0.0):
        self.name = "GP_Surrogate"
        self.grid = grid
        self.kernel = kernel
        self.X_train = None
        self.Y_train = None
        self.variance_estimates = None
        self.seed = seed
        self.mean_offset = mean_offset
        self.gp = GaussianProcessRegressor(
            kernel=self.kernel, alpha=1e-1, normalize_y=False, random_state=seed, optimizer=None)
        self.meta = {"name": self.name, "kernel": str(self.kernel)}

    def fit(self, X_id, Y, variance_estimates=None):
        self.X_train = self.grid[X_id]
        self.Y_train = Y
        self.variance_estimates = variance_estimates
        self.gp.set_params(alpha=self.variance_estimates)
        self.gp.fit(self.X_train, self.Y_train - self.mean_offset)

    def predict(self, X, return_std=False):
        mean, std = self.gp.predict(X, return_std=return_std)
        return mean + self.mean_offset, std

    def current_best(self):
        mean, _ = self.predict(self.grid, return_std=True)
        best_idx = np.argmax(mean)
        return best_idx
