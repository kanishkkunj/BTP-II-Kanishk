"""
agents.py
=========
The broker policies that are compared in this project:

  * `RandomAgent`      - baseline 1 (proposal, Sec. 5.2)
  * `RoundRobinAgent`  - baseline 2
  * `WSRAgent`         - baseline 3, the Weighted Scoring Rule of
                         Gedeon et al. (2017) as written in the proposal
  * `QLearningAgent`   - the proposed method

plus the state-discretisation functions that turn a continuous observation
into a tabular state index.
"""

from __future__ import annotations

import numpy as np

import config as C

# ==========================================================================
# State discretisation
# ==========================================================================


def _level(value: float, cuts=C.DISC_CUTS) -> int:
    """Map a utilisation in [0, 1] to {0 = low, 1 = medium, 2 = high}."""
    if value < cuts[0]:
        return 0
    if value < cuts[1]:
        return 1
    return 2


def state_compact(obs) -> tuple:
    """Compact state: the discretised CPU load of every surrogate.

    |S| = k^n = 3^5 = 243 states.

    Justification.  CPU utilisation is the attribute that (a) drives the
    service time T = k/(1-rho), (b) drives CPU-head-room failures, and
    (c) fluctuates the most over time.  Memory and round-trip time are
    quasi-static per device (small sigma in `config.SURROGATES`), so their
    effect is constant for a given action and is therefore absorbed into the
    Q-value of that action.  Section `state_full` below tests this choice
    empirically instead of just asserting it.
    """
    cpu, _mem, _lat = obs
    return tuple(_level(c) for c in cpu)


def state_full(obs) -> tuple:
    """Full state: discretised CPU *and* memory *and* latency per surrogate.

    |S| = k^(n*m) = 3^15 = 14,348,907 states.  Used only for the
    state-space-explosion ablation of Section 7.6 of the report: it is the
    literal reading of the proposal's state definition and it demonstrates
    the curse of dimensionality in practice.
    """
    cpu, mem, lat = obs
    parts = []
    for j, spec in enumerate(C.SURROGATES):
        # Latency is discretised relative to the device's own baseline, since
        # a "high" RTT means something different for each surrogate.
        lo = spec.lat_mean - spec.lat_sigma
        hi = spec.lat_mean + spec.lat_sigma
        lat_lvl = 0 if lat[j] < lo else (1 if lat[j] < hi else 2)
        parts.extend((_level(cpu[j]), _level(mem[j]), lat_lvl))
    return tuple(parts)


# ==========================================================================
# Baseline policies
# ==========================================================================


class RandomAgent:
    """Chooses a surrogate uniformly at random."""

    name = "Random"
    learns = False

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def select(self, obs, training=False):
        return int(self.rng.integers(C.N_SURROGATES))

    def update(self, *_args, **_kw):
        pass

    def end_episode(self):
        pass


class RoundRobinAgent:
    """Cycles through the surrogates in a fixed order."""

    name = "Round-Robin"
    learns = False

    def __init__(self, seed: int = 0):
        self.i = -1

    def select(self, obs, training=False):
        self.i = (self.i + 1) % C.N_SURROGATES
        return self.i

    def update(self, *_args, **_kw):
        pass

    def end_episode(self):
        pass


class WSRAgent:
    """Weighted Scoring Rule (Gedeon et al., 2017).

        score_s = w1*(1 - rho_s) + w2*(1 - mu_s) + w3*(1 - l_s / l_max)

    The broker picks arg max score.  The latency term is written in the
    normalised form (1 - l/l_max) rather than the raw 1/(l + eps) of the
    original paper: both are monotonically decreasing in latency, but the
    normalised version keeps all three terms in [0, 1] so that the weights
    are actually comparable.  With the raw reciprocal, the latency term
    silently dominates whenever the RTT is small (1/4 ms = 250).

    This policy is *state-aware* - it reacts to the current snapshot - but it
    is not *outcome-aware*: it never learns from what happened last time.
    """

    learns = False

    def __init__(self, weights=C.WSR_WEIGHTS, label: str = "WSR"):
        self.w = np.asarray(weights, dtype=float)
        self.name = label

    def select(self, obs, training=False):
        cpu, mem, lat = obs
        lat_max = max(lat.max(), 1e-9)
        score = (self.w[0] * (1.0 - cpu)
                 + self.w[1] * (1.0 - mem)
                 + self.w[2] * (1.0 - lat / lat_max))
        return int(np.argmax(score))

    def update(self, *_args, **_kw):
        pass

    def end_episode(self):
        pass


# ==========================================================================
# Proposed method
# ==========================================================================


class QLearningAgent:
    """Tabular Q-Learning broker with an epsilon-greedy policy.

        Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]

    Implementation notes worth defending in a viva
    ----------------------------------------------
    * The Q-table is a dictionary, so only the states actually visited
      occupy memory.  This is what makes the `state_full` ablation runnable.
    * Q is initialised to **zero**.  Because every real reward in this MDP is
      negative, zero is an *optimistic* initialisation: an untried action
      always looks better than a tried one, which gives the agent systematic
      (not merely random) exploration on top of epsilon-greedy.
    * Ties in `argmax` are broken **at random**.  With zero initialisation
      every state starts as a 5-way tie, and a deterministic `np.argmax`
      would always return index 0, silently biasing the agent towards S0.
    * `eps_min > 0`, so the broker keeps a small amount of exploration for
      ever and can still react to a network that changes after training.
    """

    learns = True

    def __init__(self, state_fn=state_compact, alpha=C.ALPHA, gamma=C.GAMMA,
                 eps_start=C.EPS_START, eps_min=C.EPS_MIN,
                 eps_decay=C.EPS_DECAY, seed: int = 0, label: str = "Q-Learning"):
        self.state_fn = state_fn
        self.alpha = alpha
        self.gamma = gamma
        self.eps = eps_start
        self.eps_min = eps_min
        self.eps_decay = eps_decay
        self.rng = np.random.default_rng(seed)
        self.name = label
        self.q: dict[tuple, np.ndarray] = {}
        self.counts: dict[tuple, int] = {}      # how often each state was seen
        self.updates = 0

    # ------------------------------------------------------------------
    def _row(self, state) -> np.ndarray:
        row = self.q.get(state)
        if row is None:
            row = np.zeros(C.N_SURROGATES)
            self.q[state] = row
        return row

    def greedy(self, state) -> int:
        row = self._row(state)
        best = np.flatnonzero(row == row.max())
        return int(best[0]) if best.size == 1 else int(self.rng.choice(best))

    def select(self, obs, training: bool = True) -> int:
        state = self.state_fn(obs)
        self._last_state = state
        self.counts[state] = self.counts.get(state, 0) + 1
        if training and self.rng.random() < self.eps:
            return int(self.rng.integers(C.N_SURROGATES))
        return self.greedy(state)

    def update(self, obs, action, reward, next_obs):
        state = self._last_state
        row = self._row(state)
        if next_obs is None:                 # terminal step of the episode
            target = reward
        else:
            target = reward + self.gamma * self._row(self.state_fn(next_obs)).max()
        row[action] += self.alpha * (target - row[action])
        self.updates += 1

    def end_episode(self):
        self.eps = max(self.eps_min, self.eps * self.eps_decay)

    # ------------------------------------------------------------------
    @property
    def n_states_visited(self) -> int:
        return len(self.q)

    def policy_table(self) -> dict:
        """state -> greedy action, for the states that were actually learnt."""
        return {s: int(np.argmax(r)) for s, r in self.q.items()}
