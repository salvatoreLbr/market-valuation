import numpy as np

#: Default seed: simulations are reproducible unless a different seed is given
DEFAULT_SEED = 1234


class MonteCarloEngine:
    """Geometric Brownian motion paths.

    S_{t+dt} = S_t * exp((r - q - sigma^2 / 2) * dt + sigma * sqrt(dt) * Z),
    with Z ~ N(0, 1). ``r``, ``q`` and ``sigma`` are expressed per unit of
    time and ``dt`` is the step length in the same unit (e.g. years).
    """

    def __init__(
        self,
        initial_value,
        r,
        q,
        sigma,
        dt,
        n_steps,
        n_paths,
        seed: int | None = DEFAULT_SEED,
    ):
        self.init_value = initial_value
        self.r = r
        self.q = q
        self.sigma = sigma
        self.dt = dt
        self.n = int(n_steps)
        self.N = int(n_paths)
        self.drift_dt = (self.r - self.q - 0.5 * (self.sigma * self.sigma)) * self.dt
        self.diffusion_dt = self.sigma * np.sqrt(dt)
        self.rng_obj = np.random.default_rng(seed)

    def geometric_brownian_process(self, dw_array: np.ndarray) -> np.ndarray:
        return np.cumsum(self.drift_dt + self.diffusion_dt * dw_array, axis=1)

    def path_generator(self) -> np.ndarray:
        dw_array = self.rng_obj.standard_normal(size=(self.N, self.n))
        return self.geometric_brownian_process(dw_array)

    def simulate(self) -> np.ndarray:
        """Array of shape (n_paths, n_steps): values at t = dt, 2dt, ..."""
        return self.init_value * np.exp(self.path_generator())
