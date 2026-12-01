"""
experiments.py
==============
Training loop, evaluation protocol and the four experiments reported in
Chapter 7 of the report:

  E1  Training and convergence of the Q-Learning broker
  E2  Head-to-head comparison against the three static baselines
  E3  Control: where does the measured advantage come from?
  E4  Adaptation to a non-stationary network (silent degradation)
  E5  State-space ablation: compact state vs. the literal full state

All results are written to `results/` as JSON/CSV so that the figures and
the report are generated from the measured numbers and never hard-coded.
"""

from __future__ import annotations

import csv
import itertools
import json
import os

import numpy as np

import config as C
from agents import (QLearningAgent, RandomAgent, RoundRobinAgent, WSRAgent,
                    state_compact, state_full)
from edge_env import EdgeNetworkEnv, Scenario

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


# ==========================================================================
# Core roll-out
# ==========================================================================


def run_episode(agent, scenario, training: bool, trace: bool = False):
    """Run one agent over one scenario and collect the metrics.

    `training=True` lets the agent explore and update its Q-table.
    `training=False` freezes the policy (epsilon is ignored) - this is how
    the final comparison in E2 is measured.
    """
    env = EdgeNetworkEnv(scenario)
    obs = env.reset()

    total_reward = 0.0
    n_success = 0
    sum_completion = 0.0
    picks = np.zeros(C.N_SURROGATES, dtype=int)
    causes = {"ok": 0, "cpu": 0, "mem": 0, "disconnect": 0}
    per_task = [] if trace else None

    while True:
        action = agent.select(obs, training=training)
        next_obs, reward, done, info = env.step(action)
        if training and agent.learns:
            agent.update(obs, action, reward, next_obs)

        total_reward += reward
        picks[action] += 1
        causes[info["cause"]] += 1
        if info["success"]:
            n_success += 1
            sum_completion += info["completion_time"]
        if trace:
            per_task.append((reward, int(info["success"]), action))

        if done:
            break
        obs = next_obs

    agent.end_episode()
    n = scenario.n_tasks
    return {
        "n_tasks": n,
        "total_reward": total_reward,
        "mean_reward": total_reward / n,
        "failure_rate": 100.0 * (n - n_success) / n,
        "avg_completion_ms": 1000.0 * sum_completion / max(n_success, 1),
        "picks": picks,
        "causes": causes,
        "trace": per_task,
    }


def mean_ci(values):
    """Mean and half-width of the 95% confidence interval."""
    a = np.asarray(values, dtype=float)
    if a.size < 2:
        return float(a.mean()), 0.0
    return float(a.mean()), float(1.96 * a.std(ddof=1) / np.sqrt(a.size))


# ==========================================================================
# E1 - training
# ==========================================================================


def train_agent(state_fn=state_compact, label="Q-Learning", log=print):
    agent = QLearningAgent(state_fn=state_fn, seed=7, label=label)
    history = []
    log(f"  training {label}: {C.TRAIN_EPISODES} episodes x "
        f"{C.TASKS_PER_EPISODE} tasks = "
        f"{C.TRAIN_EPISODES * C.TASKS_PER_EPISODE:,} decisions")
    for ep in range(C.TRAIN_EPISODES):
        eps_before = agent.eps
        # A fresh scenario every episode, so the broker learns a policy for
        # the *network*, not for one particular random trajectory.
        sc = Scenario(C.TASKS_PER_EPISODE, seed=C.TRAIN_SEED_BASE + ep)
        res = run_episode(agent, sc, training=True)
        history.append({
            "episode": ep + 1,
            "epsilon": eps_before,
            "total_reward": res["total_reward"],
            "mean_reward": res["mean_reward"],
            "failure_rate": res["failure_rate"],
            "avg_completion_ms": res["avg_completion_ms"],
            "states_visited": agent.n_states_visited,
        })
        if (ep + 1) % 20 == 0:
            log(f"    episode {ep + 1:>4}  eps={eps_before:5.3f}  "
                f"reward/task={res['mean_reward']:+7.3f}  "
                f"failures={res['failure_rate']:5.2f}%  "
                f"states={agent.n_states_visited}")
    return agent, history


# ==========================================================================
# E2 - evaluation of every policy on identical scenarios
# ==========================================================================


def make_policies(trained_q: QLearningAgent, tuned_weights):
    """The five brokers that are compared.  Order = order in every figure."""
    return [
        ("Random", lambda s: RandomAgent(seed=s)),
        ("Round-Robin", lambda s: RoundRobinAgent(seed=s)),
        ("WSR", lambda s: WSRAgent(C.WSR_WEIGHTS, "WSR")),
        ("WSR-Tuned", lambda s: WSRAgent(tuned_weights, "WSR-Tuned")),
        ("Q-Learning", lambda s: trained_q),
    ]


def evaluate_all(trained_q, tuned_weights, log=print):
    """Replay every policy over the same `EVAL_SEEDS` scenarios."""
    policies = make_policies(trained_q, tuned_weights)
    out = {}
    for name, factory in policies:
        runs, picks = [], np.zeros(C.N_SURROGATES, dtype=int)
        causes = {"ok": 0, "cpu": 0, "mem": 0, "disconnect": 0}
        for i in range(C.EVAL_SEEDS):
            sc = Scenario(C.EVAL_TASKS, seed=C.EVAL_SEED_BASE + i)
            agent = factory(C.EVAL_SEED_BASE + i)
            # training=False -> the Q-Learning broker acts greedily and its
            # Q-table is frozen, so the evaluation measures the *learnt
            # policy*, not the learning process.
            res = run_episode(agent, sc, training=False)
            runs.append(res)
            picks += res["picks"]
            for k in causes:
                causes[k] += res["causes"][k]
        rec = {}
        for metric in ("mean_reward", "failure_rate", "avg_completion_ms"):
            m, ci = mean_ci([r[metric] for r in runs])
            rec[metric] = m
            rec[metric + "_ci"] = ci
        rec["picks_pct"] = (100.0 * picks / picks.sum()).tolist()
        rec["causes"] = causes
        out[name] = rec
        log(f"  {name:<12} reward/task={rec['mean_reward']:+7.3f}  "
            f"failures={rec['failure_rate']:5.2f}%  "
            f"latency={rec['avg_completion_ms']:6.1f} ms")
    return out


# ==========================================================================
# Fair tuning of the WSR baseline
# ==========================================================================


def tune_wsr(log=print):
    """Grid-search the WSR weights on *training* scenarios only.

    Without this step, any win by Q-Learning could be dismissed as "you just
    picked bad weights for the baseline".  The weights are selected on
    separate scenarios and then evaluated on the held-out evaluation
    scenarios, exactly like the Q-table.
    """
    step = C.WSR_GRID_STEP
    grid = [w for w in itertools.product(np.arange(0, 1 + 1e-9, step), repeat=3)
            if abs(sum(w) - 1.0) < 1e-9]
    best, best_r, rows = None, -np.inf, []
    for w in grid:
        rewards = []
        for i in range(3):
            sc = Scenario(C.TASKS_PER_EPISODE * 2, seed=C.WSR_TUNE_SEED + i)
            res = run_episode(WSRAgent(w), sc, training=False)
            rewards.append(res["mean_reward"])
        r = float(np.mean(rewards))
        rows.append({"w1": w[0], "w2": w[1], "w3": w[2], "mean_reward": r})
        if r > best_r:
            best_r, best = r, tuple(float(x) for x in w)
    log(f"  searched {len(grid)} weight vectors; best = "
        f"w1={best[0]:.1f}, w2={best[1]:.1f}, w3={best[2]:.1f} "
        f"(reward/task={best_r:+.3f})")
    return best, rows


# ==========================================================================
# E4 - non-stationary network
# ==========================================================================


def shock_experiment(trained_q, tuned_weights, log=print):
    """One surrogate silently starts dropping 35% of tasks half-way through.

    Its CPU / memory / latency readings never change, so the degradation is
    invisible to a snapshot-based rule.  The Q-Learning broker is run in
    *online* mode here (epsilon = EPS_MIN, Q-table still updating), which is
    how it would be deployed, and so it can re-learn.
    """
    import copy
    sc = Scenario(C.SHOCK_TASKS, seed=C.SHOCK_SEED_BASE, shock=True)
    series = {}
    for name, factory in make_policies(trained_q, tuned_weights):
        if name == "Q-Learning":
            agent = copy.deepcopy(trained_q)     # keep the trained table intact
            agent.eps = C.EPS_MIN
            res = run_episode(agent, sc, training=True, trace=True)
        else:
            res = run_episode(factory(C.SHOCK_SEED_BASE), sc,
                              training=False, trace=True)
        tr = np.array(res["trace"], dtype=float)
        series[name] = {"reward": tr[:, 0].tolist(),
                        "success": tr[:, 1].tolist(),
                        "action": tr[:, 2].tolist()}
        half = sc.shock_step
        pre = tr[:half]
        post = tr[half:]
        series[name]["pre_fail"] = float(100 * (1 - pre[:, 1].mean()))
        series[name]["post_fail"] = float(100 * (1 - post[:, 1].mean()))
        series[name]["pre_reward"] = float(pre[:, 0].mean())
        series[name]["post_reward"] = float(post[:, 0].mean())
        # The tail (final quarter of the run) shows the *recovered* steady
        # state, after any re-learning has had time to take effect.
        tail = tr[int(0.75 * len(tr)):]
        series[name]["tail_fail"] = float(100 * (1 - tail[:, 1].mean()))
        series[name]["tail_reward"] = float(tail[:, 0].mean())
        log(f"  {name:<12} failures: before={series[name]['pre_fail']:5.2f}% "
            f"after={series[name]['post_fail']:5.2f}% "
            f"recovered(last 25%)={series[name]['tail_fail']:5.2f}%  "
            f"reward/task {series[name]['pre_reward']:+.3f} -> "
            f"{series[name]['tail_reward']:+.3f}")
    return {"shock_step": sc.shock_step, "series": series}


# ==========================================================================
# E3 - control experiment: where does the advantage actually come from?
# ==========================================================================


def transparency_control(log=print):
    """Remove the *latent* heterogeneity and repeat the comparison.

    This is the control that answers the obvious objection - "you only won
    because you built an environment that punishes the baseline".  Here every
    surrogate is given the same compute capability and the same disconnection
    probability, so the observable snapshot (CPU, memory, RTT) now contains
    *everything* that determines the quality of a decision.  A correctly
    tuned static scoring rule should therefore be close to optimal, and the
    gap to Q-Learning should largely disappear.

    If it does, the advantage measured in E2 is attributable to the latent
    factors, which is precisely the scientific claim of this project.
    """
    original = C.SURROGATES
    C.SURROGATES = [
        type(s)(s.name, s.cpu_mean, s.cpu_sigma, s.mem_mean, s.mem_sigma,
                s.lat_mean, s.lat_sigma, 1.0, 0.02)       # speed & drop equalised
        for s in original
    ]
    try:
        log("  (all surrogates given identical speed factor 1.00 and "
            "drop probability 0.020)")
        agent, _hist = train_agent(label="Q-Learning (transparent)", log=log)
        weights, _rows = tune_wsr(log=log)
        res = evaluate_all(agent, weights, log=log)
        out = {k: {m: v[m] for m in ("mean_reward", "failure_rate",
                                     "avg_completion_ms")}
               for k, v in res.items()}
        gap = ((res["Q-Learning"]["mean_reward"] - res["WSR-Tuned"]["mean_reward"])
               / abs(res["WSR-Tuned"]["mean_reward"]) * 100.0)
        out["gap_vs_wsr_tuned_pct"] = gap
        log(f"  remaining Q-Learning advantage over WSR-Tuned: {gap:+.1f}% "
            "(compare with the main experiment)")
        return out
    finally:
        C.SURROGATES = original


# ==========================================================================
# E5 - state-space ablation
# ==========================================================================


def state_ablation(tuned_weights, log=print):
    """Train the same agent with the literal full state and compare."""
    agent_full, hist_full = train_agent(state_fn=state_full,
                                        label="Q-Learning (full state)",
                                        log=log)
    runs = []
    for i in range(C.EVAL_SEEDS):
        sc = Scenario(C.EVAL_TASKS, seed=C.EVAL_SEED_BASE + i)
        runs.append(run_episode(agent_full, sc, training=False))
    rec = {}
    for metric in ("mean_reward", "failure_rate", "avg_completion_ms"):
        m, ci = mean_ci([r[metric] for r in runs])
        rec[metric], rec[metric + "_ci"] = m, ci
    rec["states_visited"] = agent_full.n_states_visited
    rec["nominal_states"] = 3 ** (C.N_SURROGATES * 3)
    log(f"  full state: visited {rec['states_visited']:,} of "
        f"{rec['nominal_states']:,} nominal states, "
        f"reward/task={rec['mean_reward']:+.3f}, "
        f"failures={rec['failure_rate']:.2f}%")
    return rec, hist_full


# ==========================================================================
# Orchestration
# ==========================================================================


def _save_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r[k] for k in fields})


def run_all(log=print, quick=False):
    os.makedirs(RESULTS, exist_ok=True)
    if quick:                       # smoke-test mode, used by `--quick`
        C.TRAIN_EPISODES = 20
        C.EVAL_SEEDS = 3
        C.EVAL_TASKS = 1000
        C.SHOCK_TASKS = 2000

    log("=" * 74)
    log("ADAPTIVE SURROGATE SELECTION IN EDGE NETWORKS VIA Q-LEARNING")
    log("Kanishk Kunj (202201080) | PC434 B.Tech Project | DAU Gandhinagar")
    log("=" * 74)

    log("\n[Network under test]")
    log(f"  {'surrogate':<18}{'CPU load':>11}{'memory':>11}{'RTT(ms)':>10}"
        f"{'speed':>8}{'drop':>8}")
    for s in C.SURROGATES:
        log(f"  {s.name:<18}{s.cpu_mean:>6.2f}+-{s.cpu_sigma:<4.2f}"
            f"{s.mem_mean:>6.2f}+-{s.mem_sigma:<4.2f}"
            f"{s.lat_mean:>10.0f}{s.speed_factor:>8.2f}{s.drop_prob:>8.3f}")
    log("  (speed factor and drop probability are LATENT: the broker cannot")
    log("   measure them, it can only infer them from task outcomes)")

    log("\n[E1] Training the Q-Learning broker")
    agent, history = train_agent(log=log)
    log(f"  done: {agent.n_states_visited} of {3 ** C.N_SURROGATES} "
        f"reachable states learnt, {agent.updates:,} Q-updates, "
        f"final eps={agent.eps:.3f}")

    log("\n[Baseline tuning] Grid search over WSR weights (training data only)")
    tuned_weights, wsr_rows = tune_wsr(log=log)

    log(f"\n[E2] Evaluation: {C.EVAL_SEEDS} unseen scenarios x "
        f"{C.EVAL_TASKS:,} tasks, identical for every broker")
    eval_res = evaluate_all(agent, tuned_weights, log=log)

    log("\n[E3] Control: latent heterogeneity removed "
        "(is the baseline being treated fairly?)")
    control = transparency_control(log=log)

    log("\n[E4] Non-stationary network: "
        f"{C.SURROGATES[C.SHOCK_SURROGATE].name} silently starts dropping "
        f"{C.SHOCK_DROP_PROB:.0%} of tasks")
    shock = shock_experiment(agent, tuned_weights, log=log)

    log("\n[E5] State-space ablation: compact state vs. full state")
    ablation, hist_full = state_ablation(tuned_weights, log=log)

    # ---------------- improvement summary ----------------
    ql = eval_res["Q-Learning"]
    log("\n[Summary] Q-Learning vs. the best static baseline")
    best_base = max((k for k in eval_res if k != "Q-Learning"),
                    key=lambda k: eval_res[k]["mean_reward"])
    b = eval_res[best_base]
    log(f"  best static baseline: {best_base}")
    log(f"  reward/task : {b['mean_reward']:+.3f} -> {ql['mean_reward']:+.3f}"
        f"   ({100 * (ql['mean_reward'] - b['mean_reward']) / abs(b['mean_reward']):+.1f}%)")
    log(f"  failure rate: {b['failure_rate']:.2f}% -> {ql['failure_rate']:.2f}%"
        f"   ({100 * (ql['failure_rate'] - b['failure_rate']) / b['failure_rate']:+.1f}%)")
    log(f"  latency     : {b['avg_completion_ms']:.1f} ms -> "
        f"{ql['avg_completion_ms']:.1f} ms"
        f"   ({100 * (ql['avg_completion_ms'] - b['avg_completion_ms']) / b['avg_completion_ms']:+.1f}%)")

    # ---------------- persist everything ----------------
    summary = {
        "config": {
            "surrogates": [s.__dict__ for s in C.SURROGATES],
            "alpha": C.ALPHA, "gamma": C.GAMMA,
            "eps_start": C.EPS_START, "eps_min": C.EPS_MIN,
            "eps_decay": C.EPS_DECAY,
            "train_episodes": C.TRAIN_EPISODES,
            "tasks_per_episode": C.TASKS_PER_EPISODE,
            "eval_tasks": C.EVAL_TASKS, "eval_seeds": C.EVAL_SEEDS,
            "beta": C.BETA, "r_fail": C.R_FAIL,
            "arrival_rate": C.ARRIVAL_RATE,
            "disc_cuts": list(C.DISC_CUTS),
            "wsr_weights": list(C.WSR_WEIGHTS),
            "wsr_tuned_weights": list(tuned_weights),
            "wsr_grid_size": len(wsr_rows),
        },
        "evaluation": eval_res,
        "best_static_baseline": best_base,
        "shock": {k: {m: v[m] for m in
                      ("pre_fail", "post_fail", "tail_fail",
                       "pre_reward", "post_reward", "tail_reward")}
                  for k, v in shock["series"].items()},
        "ablation": ablation,
        "control_transparent": control,
        "training": {
            "states_visited": agent.n_states_visited,
            "q_updates": agent.updates,
            "final_epsilon": agent.eps,
        },
    }
    with open(os.path.join(RESULTS, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    _save_csv(os.path.join(RESULTS, "training_history.csv"), history,
              ["episode", "epsilon", "total_reward", "mean_reward",
               "failure_rate", "avg_completion_ms", "states_visited"])
    _save_csv(os.path.join(RESULTS, "training_history_full_state.csv"),
              hist_full,
              ["episode", "epsilon", "total_reward", "mean_reward",
               "failure_rate", "avg_completion_ms", "states_visited"])
    _save_csv(os.path.join(RESULTS, "wsr_weight_search.csv"), wsr_rows,
              ["w1", "w2", "w3", "mean_reward"])
    _save_csv(os.path.join(RESULTS, "comparison.csv"),
              [{"policy": k,
                "reward_per_task": v["mean_reward"],
                "reward_ci95": v["mean_reward_ci"],
                "failure_rate_pct": v["failure_rate"],
                "failure_ci95": v["failure_rate_ci"],
                "avg_completion_ms": v["avg_completion_ms"],
                "completion_ci95": v["avg_completion_ms_ci"]}
               for k, v in eval_res.items()],
              ["policy", "reward_per_task", "reward_ci95", "failure_rate_pct",
               "failure_ci95", "avg_completion_ms", "completion_ci95"])

    # The trained Q-table, saved as the "tangible output" promised in the
    # consent form.  Keys are stringified because JSON needs string keys.
    with open(os.path.join(RESULTS, "q_table.json"), "w", encoding="utf-8") as fh:
        json.dump({str(list(s)): r.tolist() for s, r in agent.q.items()},
                  fh, indent=1)

    with open(os.path.join(RESULTS, "shock_series.json"), "w",
              encoding="utf-8") as fh:
        json.dump(shock, fh)

    log(f"\n  results written to  results/")
    log("  figures/ and the PDF report are generated next.")
    return summary, history, hist_full, shock, agent
