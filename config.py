"""
config.py
=========
Every tunable parameter of the project lives here, so that an examiner can see
the full experimental setup in one place and reproduce it exactly.

Project : Adaptive Surrogate Selection in Edge Networks via Q-Learning
          Based Autonomous Agents
Student : Kanishk Kunj (202201080)
Course  : PC434 - B.Tech Project (On-Campus), DAU (formerly DA-IICT)
"""

from dataclasses import dataclass

# --------------------------------------------------------------------------
# 1. Surrogate model
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SurrogateSpec:
    """Static description of one surrogate (an edge device offering compute).

    The *observable* attributes (cpu, mem, latency) are what the broker can
    measure through heartbeats.  `speed_factor` and `drop_prob` are *latent*:
    they are properties of the real device that no snapshot reveals.  They can
    only be discovered by observing the outcome of past offloading decisions,
    which is exactly what the Q-Learning broker does and what a static scoring
    rule cannot do.
    """

    name: str          # human readable label
    cpu_mean: float    # stationary mean of CPU utilisation  rho in [0,1]
    cpu_sigma: float   # stationary std. dev. of CPU utilisation
    mem_mean: float    # stationary mean of memory utilisation mu in [0,1]
    mem_sigma: float   # stationary std. dev. of memory utilisation
    lat_mean: float    # baseline broker->surrogate RTT (milliseconds)
    lat_sigma: float   # std. dev. of the RTT noise (milliseconds)
    speed_factor: float  # LATENT: compute capability (1.0 = reference device)
    drop_prob: float     # LATENT: probability the surrogate disconnects


# A heterogeneous 5-node edge network (n = 5, as stated in the proposal).
SURROGATES = [
    # Co-located edge router: superb network proximity, but its CPU load
    # swings wildly, so it is only a good choice *in the right state*.
    SurrogateSpec("S0-EdgeRouter",   0.55, 0.22, 0.50, 0.08,  4.0, 1.0, 1.00, 0.010),
    # Home gateway: unexciting but steady - the dependable work-horse.
    SurrogateSpec("S1-HomeGateway",  0.40, 0.08, 0.40, 0.05, 20.0, 3.0, 1.00, 0.010),
    # Set-top box: plenty of idle CPU, but memory sits close to the limit.
    SurrogateSpec("S2-SetTopBox",    0.30, 0.06, 0.84, 0.05, 50.0, 5.0, 1.50, 0.020),
    # Mobile peer: looks the *best* on every observable metric (idle CPU,
    # free memory, low RTT) yet it is weak hardware and often disconnects.
    # This is the trap that a snapshot-based scoring rule walks into.
    SurrogateSpec("S3-MobilePeer",   0.25, 0.15, 0.25, 0.10,  8.0, 4.0, 2.50, 0.100),
    # Micro-cloudlet: heavily used, but powerful and very reliable.
    SurrogateSpec("S4-MicroCloudlet", 0.65, 0.06, 0.30, 0.04, 10.0, 2.0, 0.70, 0.005),
]

N_SURROGATES = len(SURROGATES)

# AR(1) memory of the resource-utilisation processes.  phi -> 1 means slowly
# drifting load; phi -> 0 means white noise.  0.85 gives realistic bursts.
AR_PHI = 0.85

# --------------------------------------------------------------------------
# 2. Task model
# --------------------------------------------------------------------------

# A task needs 1 CPU unit and 100 MB of RAM (proposal, Sec. 3.2).  Expressed
# as the fraction of head-room the surrogate must still have free.
CPU_HEADROOM_REQ = 0.15   # task fails if (1 - rho) < 0.15
MEM_HEADROOM_REQ = 0.10   # task fails if (1 - mu)  < 0.10

# Service time model (proposal, Sec. 5.1):  T = k / (1 - rho), scaled by the
# device's compute capability, plus the network round-trip time.
SERVICE_CONST = 0.10      # k, in seconds
ARRIVAL_RATE = 2.0        # Poisson task arrivals, lambda = 2 tasks/second

# --------------------------------------------------------------------------
# 3. Reward function (proposal, Sec. 4.2.3)
# --------------------------------------------------------------------------

BETA = 4.0        # reward on success  =  -BETA * L   (L in seconds)
R_FAIL = 5.0      # reward on failure  =  -R_FAIL

# --------------------------------------------------------------------------
# 4. Q-Learning hyper-parameters (proposal, Sec. 4.1 - 4.3)
# --------------------------------------------------------------------------

ALPHA = 0.10          # learning rate
GAMMA = 0.90          # discount factor
EPS_START = 1.00      # initial exploration rate
EPS_MIN = 0.05        # floor, kept > 0 so the agent never stops adapting
EPS_DECAY = 0.96      # multiplicative decay, applied once per episode

TRAIN_EPISODES = 120      # number of training episodes
TASKS_PER_EPISODE = 500   # tasks per episode  -> 60,000 training decisions

# State discretisation: each attribute is mapped to {low, medium, high}
# using these two cut points (proposal, Sec. 4.2.1: k = 3 levels).
DISC_CUTS = (0.45, 0.70)

# --------------------------------------------------------------------------
# 5. Evaluation protocol
# --------------------------------------------------------------------------

EVAL_TASKS = 5000     # tasks per evaluation scenario
EVAL_SEEDS = 10       # independent scenarios -> mean +/- 95% CI

SHOCK_TASKS = 10000   # length of the non-stationary experiment
SHOCK_AT = 0.50       # fraction of the run at which the shock happens
SHOCK_SURROGATE = 1   # S1-HomeGateway starts silently dropping tasks
SHOCK_DROP_PROB = 0.35

# Weights of the Weighted Scoring Rule baseline (proposal, Sec. 5.2):
# score = w1*(1-rho) + w2*(1-mu) + w3*(1 - lat/lat_max)
WSR_WEIGHTS = (0.40, 0.30, 0.30)

# Grid used to find the best possible weights for the WSR baseline, so that
# the comparison against Q-Learning cannot be dismissed as "badly tuned WSR".
WSR_GRID_STEP = 0.2

# --------------------------------------------------------------------------
# 6. Reproducibility
# --------------------------------------------------------------------------

TRAIN_SEED_BASE = 1_000
EVAL_SEED_BASE = 90_000
SHOCK_SEED_BASE = 70_000
WSR_TUNE_SEED = 5_000
