"""The two inverse problems of the paper (signal denoising and CT of randomized Shepp-Logan phantoms),
built in one place for the experiments, the lookup-table scripts and the figure scripts.
"""
import numpy as np
import scipy.linalg
from scipy.sparse import eye as sparse_eye
from src.InverseProblems.bip import Signal_BIP, RandomSheppLogan_BIP
from src.InverseProblems.vip import VariationalInverseProblem
from src.InverseProblems.regularizer import SmoothTVRegularizer, TikhonovRegularizer, difference_operator


def parameter_grid(lambdas, taus, nu):
    """All (lambda, tau, nu) combinations; lambda varies slowest (= index order of the lookup tables)."""
    return np.array([(lam, tau, nu) for lam in lambdas for tau in taus])


# ---- signal denoising -------------------------------------------------------------------------
DENOISING_NU = 10 ** (-2.5)
DENOISING_GRID = parameter_grid(np.logspace(-7, 7, 20), np.logspace(-7, 0, 20), DENOISING_NU)


def signal_denoising_problem(seed, n=256, sigma=np.sqrt(1 / 1000), grid=None):
    h = 1 / (n - 1)
    laplacian = -np.eye(n, k=-1) + 2 * np.eye(n) - np.eye(n, k=1)
    S = scipy.linalg.sqrtm(0.001 * laplacian / h**2)
    regularizers = [TikhonovRegularizer(S=S, lam=1.0),
                    SmoothTVRegularizer(D=difference_operator(n=n), data_format="1D", tau=1.0, nu=DENOISING_NU)]
    bip = Signal_BIP(n, rng=np.random.default_rng(seed=seed), sigma=sigma)
    return bip, VariationalInverseProblem(bip=bip, regularizers=regularizers, parameter_grid=grid)


# ---- CT (randomized Shepp-Logan phantoms) -----------------------------------------------------
CT_NU = 1e-3
CT_GRID = parameter_grid(np.logspace(-5, 5, 40), np.logspace(-7, 0, 40), CT_NU)


def ct_problem(seed=500, n=128, num_rays=100, num_angles=100, sigma=0.01, grid=None):
    row = np.linspace(-1, 1, n + 1)
    pixel_bounds = dict(
        xd=np.repeat(row[:-1], n).flatten(order="F"), xu=np.repeat(row[1:], n).flatten(order="F"),
        yd=np.tile(row[:-1], n).flatten(order="F"), yu=np.tile(row[1:], n).flatten(order="F"),
    )
    regularizers = [TikhonovRegularizer(S=sparse_eye(n**2, format="csr"), lam=1.0),
                    SmoothTVRegularizer(D=difference_operator(n=n), data_format="2D", tau=1.0, nu=CT_NU)]
    bip = RandomSheppLogan_BIP(num_rays=num_rays, thetas=np.linspace(0, np.pi, num_angles),
                               seed=seed, sigma=sigma, **pixel_bounds)
    return bip, VariationalInverseProblem(bip=bip, regularizers=regularizers, parameter_grid=grid)
