"""
edge_env.py
===========
The simulation environment: a heterogeneous edge network with a broker, five
surrogates and a stochastic stream of offloading requests.

Design note - why the "world" is pre-generated
----------------------------------------------
`Scenario` draws the *entire* trajectory of surrogate utilisation, network
latency and disconnection events **before** the run starts.  The broker's
action does not influence how the surrogates' load evolves (load is driven by
the surrogates' own users, not by our single task), so pre-drawing the world
is faithful to the model and buys two important things:

1. **Fairness.**  Every policy is replayed against a byte-for-byte identical
   world, so any difference in the measured metrics is caused purely by the
   decisions taken - the method of *common random numbers*.
2. **Reproducibility.**  A scenario is fully determined by its seed.
"""

from __future__ import annotations

import numpy as np

import config as C


class Scenario:
    """A pre-generated, fully reproducible realisation of the edge network."""

    def __init__(self, n_tasks: int, seed: int, shock: bool = False):
        self.n_tasks = n_tasks
        self.seed = seed
        self.shock = shock
        rng = np.random.default_rng(seed)
        n = C.N_SURROGATES

        self.cpu = np.empty((n_tasks, n))
        self.mem = np.empty((n_tasks, n))
        self.lat = np.empty((n_tasks, n))

        # --- resource utilisation: AR(1) processes -------------------------
        # x_t = m + phi*(x_{t-1} - m) + e_t ,  e_t ~ N(0, s_e^2)
        # The innovation std. dev. is scaled by sqrt(1 - phi^2) so that the
        # *stationary* std. dev. of the process equals the configured sigma.
        phi = C.AR_PHI
        innov_scale = np.sqrt(1.0 - phi ** 2)
        for j, spec in enumerate(C.SURROGATES):
            self.cpu[:, j] = self._ar1(rng, n_tasks, spec.cpu_mean,
                                       spec.cpu_sigma, phi, innov_scale)
            self.mem[:, j] = self._ar1(rng, n_tasks, spec.mem_mean,
                                       spec.mem_sigma, phi, innov_scale)
            # Network latency: baseline + i.i.d. Gaussian jitter.
            self.lat[:, j] = np.clip(
                spec.lat_mean + rng.normal(0.0, spec.lat_sigma, n_tasks),
                0.5, None)

        # --- latent disconnection events ----------------------------------
        # drop_prob[t, j] is the probability that surrogate j is unreachable
        # for the task that arrives at step t.  `coin` is the uniform draw it
        # is compared against; drawing it up-front keeps policies comparable.
        self.coin = rng.random((n_tasks, n))
        self.drop_prob = np.tile(
            np.array([s.drop_prob for s in C.SURROGATES]), (n_tasks, 1))

        self.shock_step = None
        if shock:
            # Non-stationary experiment: half-way through the run one
            # surrogate starts silently dropping tasks.  Its CPU, memory and
            # latency readings stay completely unchanged, so the degradation
            # is *invisible* to any snapshot-based scoring rule.
            self.shock_step = int(C.SHOCK_AT * n_tasks)
            self.drop_prob[self.shock_step:, C.SHOCK_SURROGATE] = C.SHOCK_DROP_PROB

        # --- Poisson task arrivals (lambda = C.ARRIVAL_RATE) ---------------
        inter = rng.exponential(1.0 / C.ARRIVAL_RATE, n_tasks)
        self.arrival_times = np.cumsum(inter)

    @staticmethod
    def _ar1(rng, length, mean, sigma, phi, innov_scale):
        out = np.empty(length)
        x = mean + rng.normal(0.0, sigma)          # start in the stationary dist.
        for t in range(length):
            x = mean + phi * (x - mean) + rng.normal(0.0, sigma * innov_scale)
            out[t] = x
        # Utilisation is a fraction, so it is clipped to a valid range.
        return np.clip(out, 0.01, 0.99)


class EdgeNetworkEnv:
    """Gym-style environment wrapping a `Scenario`.

    observation : (cpu[n], mem[n], lat_ms[n])  - what the broker measures
    action      : index of the chosen surrogate, 0 .. n-1
    reward      : -BETA * L  on success,  -R_FAIL  on failure
    """

    def __init__(self, scenario: Scenario):
        self.sc = scenario
        self.t = 0

    # ------------------------------------------------------------------ API
    def reset(self):
        self.t = 0
        return self._observe()

    def _observe(self):
        t = self.t
        return (self.sc.cpu[t].copy(), self.sc.mem[t].copy(), self.sc.lat[t].copy())

    def step(self, action: int):
        """Dispatch the current task to `action` and return the outcome."""
        t = self.t
        spec = C.SURROGATES[action]
        cpu = self.sc.cpu[t, action]
        mem = self.sc.mem[t, action]
        lat_ms = self.sc.lat[t, action]

        # --- did the task succeed? ---------------------------------------
        enough_cpu = (1.0 - cpu) >= C.CPU_HEADROOM_REQ
        enough_mem = (1.0 - mem) >= C.MEM_HEADROOM_REQ
        reachable = self.sc.coin[t, action] >= self.sc.drop_prob[t, action]
        success = bool(enough_cpu and enough_mem and reachable)

        if success:
            # Total response time = network RTT + execution time, where the
            # execution time grows as the surrogate's free CPU shrinks and is
            # scaled by the device's (latent) compute capability.
            exec_s = spec.speed_factor * C.SERVICE_CONST / (1.0 - cpu)
            completion = lat_ms / 1000.0 + exec_s
            reward = -C.BETA * completion
            cause = "ok"
        else:
            completion = float("nan")
            reward = -C.R_FAIL
            cause = ("cpu" if not enough_cpu else
                     "mem" if not enough_mem else "disconnect")

        self.t += 1
        done = self.t >= self.sc.n_tasks
        next_obs = None if done else self._observe()
        info = {
            "success": success,
            "completion_time": completion,
            "cause": cause,
            "action": action,
            "sim_time": float(self.sc.arrival_times[t]),
        }
        return next_obs, reward, done, info
