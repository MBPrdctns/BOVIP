from abc import ABC, abstractmethod
import numpy as np
from scipy.sparse import coo_matrix


class BIP(ABC):
    """Abstract base class for Bayesian / statistical inverse problems, i.e. the data model

        x ~ prior,   y = A x + eps,   eps ~ N(0, sigma^2 I).

    Subclasses define the prior, the forward operator (stored as self.A, which
    vip.py uses directly) and the noise. BOVIP uses this class only to draw
    (x, y) pairs for the upper-level objective E ||x_hat_lambda(y) - x||_1.
    """
    @abstractmethod
    def prior_sample(self, m=None):
        """Returns m samples from the prior in shape (m, parameter.shape)."""
        pass

    @abstractmethod
    def noise_sample(self, m=None):
        """returns m samples of noise in shape (m, observation.shape)."""
        pass

    @abstractmethod
    def forward_model(self, x):
        """Computes the (unnoisy) forward mapping on a batch."""
        pass

    def Jacobian(self, x):
        """Computes the Jacobian of the forward model at x."""
        pass

    @abstractmethod
    def sample_data(self, N):
        """Returns N parameter, observation pairs (X, Y)."""
        pass

    @abstractmethod
    def distance_param(self, x, y):
        """Distance metric between x and y in parameter space."""
        pass

    @abstractmethod
    def distance_obs(self, x, y):
        """Distance metric between x and y in observation space."""
        pass


class Signal_BIP(BIP):
    def __init__(self, grid_size=256, sigma=np.sqrt(1e-3), rng=None, dtype=float):
        self.name = "Signal_BIP"
        self.grid_size = int(grid_size)
        self.sigma = float(sigma)
        self.rng = np.random.default_rng(rng)
        self.dtype = dtype
        self.t = np.linspace(0.0, 1.0, self.grid_size, dtype=self.dtype)
        self.A = np.eye(self.grid_size, dtype=self.dtype)
        self.meta = {"name": self.name,
                     "grid_size": self.grid_size, "sigma": self.sigma}

    def prior_sample(self, m=1):
        """
        Sample box signals.
        """
        C = self.rng.uniform(1/8, 1/4, size=m)
        R = self.rng.uniform(3/8, 7/8, size=m)
        t = self.t[None, :]
        C = C[:, None]
        R = R[:, None]
        X = ((t >= C) & (t <= R)).astype(self.dtype)
        return X

    def noise_sample(self, m=1):
        return self.rng.normal(0.0, self.sigma, size=(m, self.grid_size)).astype(self.dtype)

    def forward_model(self, x):
        return x

    def Jacobian(self, x):
        return np.eye(self.grid_size)

    def sample_data(self, N):
        X = self.prior_sample(N)
        Y = self.forward_model(X) + self.noise_sample(N)
        return X, Y

    def distance_param(self, x_1, x_2):
        return np.linalg.norm(x_1 - x_2)

    def distance_obs(self, y_1, y_2):
        return np.linalg.norm(y_1 - y_2)


class RandomSheppLogan_BIP(BIP):
    """
    Statistical inverse problem

        X ~ randomized Shepp-Logan prior
        Y = A X + epsilon

    where A is an explicit parallel-beam Radon system matrix.

    Shapes
    ------
    prior_sample(m):
        (m, n, n)

    noise_sample(m):
        (m, num_angles * num_rays)

    forward_model(x):
        x : (n^2,) or (m, n^2)
        y : (num_angles*num_rays,) or (m, num_angles*num_rays)

    sample_data(N):
        X : (N, n^2)
        Y : (N, num_angles*num_rays)

    Jacobian(x):
        A : sparse matrix of shape
            (num_angles*num_rays, n^2)
    """

    # Modified Shepp-Logan phantom:
    #
    # [intensity, a, b, x0, y0, angle_degrees]
    BASE_ELLIPSES = np.array([
        [1.00, 0.6900, 0.9200,  0.0000,  0.0000,   0.0],
        [-0.80, 0.6624, 0.8740,  0.0000, -0.0184,   0.0],
        [-0.20, 0.1100, 0.3100,  0.2200,  0.0000, -18.0],
        [-0.20, 0.1600, 0.4100, -0.2200,  0.0000,  18.0],
        [0.10, 0.2100, 0.2500,  0.0000,  0.3500,   0.0],
        [0.10, 0.0460, 0.0460,  0.0000,  0.1000,   0.0],
        [0.10, 0.0460, 0.0460,  0.0000, -0.1000,   0.0],
        [0.10, 0.0460, 0.0230, -0.0800, -0.6050,   0.0],
        [0.10, 0.0230, 0.0230,  0.0000, -0.6060,   0.0],
        [0.10, 0.0230, 0.0460,  0.0600, -0.6050,   0.0],
    ], dtype=float)

    def __init__(
        self,
        num_rays,
        xd,
        yd,
        xu,
        yu,
        thetas,
        sigma=1e-2,
        seed=500,

        # phantom randomization
        intensity_jitter=0.10,
        scale_jitter=0.06,
        translation_jitter=0.025,
        rotation_jitter_deg=5.0,
        drop_probability=0.02,

        # render at higher resolution and average down
        supersampling=2,
    ):
        self.name = "RandomSheppLogan_BIP"

        self.num_rays = num_rays
        self.theta = np.asarray(thetas).ravel()
        self.sigma = sigma

        self.rng = np.random.default_rng(seed)

        self.n = int(np.sqrt(len(xd)))

        if self.n * self.n != len(xd):
            raise ValueError("len(xd) must be a perfect square.")

        self.A = self.compute_A(
            num_rays,
            self.n,
            xd,
            yd,
            xu,
            yu,
            self.theta
        )

        self.intensity_jitter = intensity_jitter
        self.scale_jitter = scale_jitter
        self.translation_jitter = translation_jitter
        self.rotation_jitter_deg = rotation_jitter_deg
        self.drop_probability = drop_probability
        self.supersampling = supersampling

        self.L = None
        self.mu = None

        self.meta = {
            "name": self.name,
            "num_rays": self.num_rays,
            "sigma": self.sigma,
            "thetas": self.theta,
            "image_size": self.n,
            "intensity_jitter": intensity_jitter,
            "scale_jitter": scale_jitter,
            "translation_jitter": translation_jitter,
            "rotation_jitter_deg": rotation_jitter_deg,
            "drop_probability": drop_probability,
        }

    def prior_sample(self, m=None):
        """
        Draw m independent randomized Shepp-Logan images.

        Returns
        -------
        samples : ndarray
            shape (m, n, n)

        If m is None, returns one image with shape (n, n).
        """
        if m is None:
            return self.random_shepp_logan()

        samples = [
            self.random_shepp_logan()
            for _ in range(m)
        ]

        return np.asarray(samples, dtype=float)

    def random_shepp_logan(self):
        """
        Generate one randomized Shepp-Logan-like phantom.

        Each ellipse receives independent perturbations in:
        - intensity
        - semi-axis lengths
        - position
        - rotation

        Inner ellipses may also be removed with small probability.
        """

        params = self.BASE_ELLIPSES.copy()

        E = len(params)

        # intensity perturbation
        params[:, 0] *= (
            1.0
            + self.intensity_jitter
            * self.rng.normal(size=E)
        )

        # axis perturbations
        params[:, 1] *= (
            1.0
            + self.scale_jitter
            * self.rng.normal(size=E)
        )

        params[:, 2] *= (
            1.0
            + self.scale_jitter
            * self.rng.normal(size=E)
        )

        # ensure positive semi-axis lengths
        params[:, 1] = np.maximum(params[:, 1], 1e-3)
        params[:, 2] = np.maximum(params[:, 2], 1e-3)

        # position perturbations
        params[:, 3] += (
            self.translation_jitter
            * self.rng.normal(size=E)
        )

        params[:, 4] += (
            self.translation_jitter
            * self.rng.normal(size=E)
        )

        # rotation perturbation
        params[:, 5] += (
            self.rotation_jitter_deg
            * self.rng.normal(size=E)
        )

        # supersampled rendering
        r = self.supersampling
        nr = self.n * r

        coords = np.linspace(
            -1.0,
            1.0,
            nr,
            endpoint=True
        )

        yy, xx = np.meshgrid(
            coords,
            coords,
            indexing="ij"
        )

        image = np.zeros(
            (nr, nr),
            dtype=float
        )

        for e, (
            intensity,
            a,
            b,
            x0,
            y0,
            angle_deg
        ) in enumerate(params):

            # Do not drop the two main head ellipses.
            if e >= 2:
                if self.rng.random() < self.drop_probability:
                    continue

            theta = np.deg2rad(angle_deg)

            ct = np.cos(theta)
            st = np.sin(theta)

            x = xx - x0
            y = yy - y0

            # rotate coordinates into ellipse frame
            xr = x * ct + y * st
            yr = -x * st + y * ct

            inside = (
                (xr / a) ** 2
                + (yr / b) ** 2
                <= 1.0
            )

            image[inside] += intensity

        # Downsample by block averaging
        if r > 1:
            image = image.reshape(
                self.n, r,
                self.n, r
            ).mean(axis=(1, 3))

        image = np.clip(
            image,
            0.0,
            None
        )

        return image

    def noise_sample(self, m=None):
        """
        Gaussian observation noise.

        Returns
        -------
        m=None:
            shape (num_angles*num_rays,)

        m=k:
            shape (k, num_angles*num_rays)
        """

        if m is None:
            return self.rng.normal(
                loc=0.0,
                scale=self.sigma,
                size=self.A.shape[0]
            )

        return self.rng.normal(
            loc=0.0,
            scale=self.sigma,
            size=(m, self.A.shape[0])
        )

    def forward_model(self, x):
        """
        Apply the discretized Radon transform.

        Input
        -----
        x : ndarray
            shape (n^2,)
            or
            shape (m, n^2)

        Output
        ------
        shape (num_angles*num_rays,)
        or
        shape (m, num_angles*num_rays)
        """

        x = np.asarray(x)

        single = x.ndim == 1

        x = np.atleast_2d(x)

        if x.shape[1] != self.A.shape[1]:
            raise ValueError(
                f"Expected x with {self.A.shape[1]} entries, "
                f"got {x.shape[1]}."
            )

        y = x @ self.A.T
        y = np.asarray(y)

        return y[0] if single else y

    def Jacobian(self, x=None):
        """
        The forward model is linear:

            F(x) = A x

        therefore

            DF(x) = A

        for every x.
        """
        return self.A

    def sample_data(self, N):
        """
        Generate

            X_i ~ prior
            Y_i = A X_i + epsilon_i

        Returns
        -------
        X : ndarray, shape (N, n^2)
        Y : ndarray, shape (N, num_angles*num_rays)
        """

        X_img = self.prior_sample(N)
        X = X_img.transpose(
            0, 2, 1
        ).reshape(N, -1)

        Y = (
            self.forward_model(X)
            + self.noise_sample(N)
        )

        return X, Y

    def distance_param(self, x, y):
        return np.linalg.norm(
            np.asarray(x) - np.asarray(y)
        )

    def distance_obs(self, x, y):
        return np.linalg.norm(
            np.asarray(x) - np.asarray(y)
        )

    def compute_A(
        self,
        K,
        n,
        xd,
        yd,
        xu,
        yu,
        theta
    ):
        """
        Construct parallel-beam tomography matrix.

        A has shape

            (len(theta) * K, n^2)

        where each row corresponds to one detector ray and
        each column corresponds to one image pixel.
        """

        xd = np.asarray(xd)
        yd = np.asarray(yd)
        xu = np.asarray(xu)
        yu = np.asarray(yu)
        theta = np.asarray(theta).ravel()

        M = theta.size

        # detector offsets
        s = (
            -1.0
            + 2.0 / (K - 1)
            * np.arange(K)
        )

        I = []
        J = []
        V = []

        tol = np.finfo(float).eps

        for m in range(M):

            cc = np.cos(theta[m])
            ss = np.sin(theta[m])

            for k in range(K):

                ray_row = m * K + k

                # horizontal special case
                if abs(cc) < tol:

                    aux = (
                        (yd <= s[k])
                        & (s[k] < yu)
                    )

                    idx = np.nonzero(aux)[0]

                    I.extend(
                        [ray_row] * idx.size
                    )

                    J.extend(
                        idx.tolist()
                    )

                    V.extend(
                        (xu[idx] - xd[idx]).tolist()
                    )

                # vertical special case
                elif abs(ss) < tol:

                    aux = (
                        (xd < s[k])
                        & (s[k] <= xu)
                    )

                    idx = np.nonzero(aux)[0]

                    I.extend(
                        [ray_row] * idx.size
                    )

                    J.extend(
                        idx.tolist()
                    )

                    V.extend(
                        (yu[idx] - yd[idx]).tolist()
                    )

                # general ray
                elif cc > 0:

                    tmp = (
                        np.minimum(
                            (xu - s[k] * cc) / ss,
                            (s[k] * ss - yd) / cc
                        )
                        -
                        np.maximum(
                            (xd - s[k] * cc) / ss,
                            (s[k] * ss - yu) / cc
                        )
                    )

                    aux = tmp > 0

                    idx = np.nonzero(aux)[0]

                    I.extend(
                        [ray_row] * idx.size
                    )

                    J.extend(
                        idx.tolist()
                    )

                    V.extend(
                        tmp[idx].tolist()
                    )

                else:

                    tmp = (
                        np.minimum(
                            (xu - s[k] * cc) / ss,
                            (s[k] * ss - yu) / cc
                        )
                        -
                        np.maximum(
                            (xd - s[k] * cc) / ss,
                            (s[k] * ss - yd) / cc
                        )
                    )

                    aux = tmp > 0

                    idx = np.nonzero(aux)[0]

                    I.extend(
                        [ray_row] * idx.size
                    )

                    J.extend(
                        idx.tolist()
                    )

                    V.extend(
                        tmp[idx].tolist()
                    )

        A = coo_matrix(
            (V, (I, J)),
            shape=(M * K, n * n)
        ).tocsr()

        return A

    def update_convexity_parameters(self):
        """
        Computes spectral properties of A^T A.

        For n=64 this is a 4096 x 4096 matrix, so converting
        to dense can be expensive.
        """

        if self.L is None and self.mu is None:

            ATA = (
                self.A.T @ self.A
            ).toarray()

            self.L = np.linalg.eigvalsh(
                ATA
            ).max()

            self.mu = np.linalg.eigvalsh(
                ATA
            ).min()
