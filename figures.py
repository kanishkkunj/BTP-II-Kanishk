"""
figures.py
==========
Generates every figure used in the report from the measured results.
No number in any figure is typed by hand.
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")                      # head-less rendering
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import config as C

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")

POLICY_ORDER = ["Random", "Round-Robin", "WSR", "WSR-Tuned", "Q-Learning"]
COLORS = {
    "Random": "#9aa0a6",
    "Round-Robin": "#5b8db8",
    "WSR": "#e8a33d",
    "WSR-Tuned": "#b5701a",
    "Q-Learning": "#2e7d32",
}
SURR_COLORS = ["#4e79a7", "#f28e2b", "#76b7b2", "#e15759", "#59a14f"]

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.axisbelow": True,
    "figure.facecolor": "white",
})


def _save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    path = os.path.join(FIG, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"    {name}")
    return path


def _moving(x, w):
    x = np.asarray(x, dtype=float)
    if len(x) < w:
        return x
    return np.convolve(x, np.ones(w) / w, mode="valid")


# ==========================================================================
# Fig 1 - system architecture
# ==========================================================================


def fig_architecture():
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    ax.set_xlim(0, 10)
    ax.set_ylim(0.3, 6.0)
    ax.axis("off")
    ax.grid(False)

    def box(x, y, w, h, text, fc, ec="#333333"):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.08,rounding_size=0.12",
                                    fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=8.5, linespacing=1.4)

    def arrow(p, q, label, off=(0, 0.18), style="-|>", color="#333333"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style,
                                     mutation_scale=12, lw=1.1, color=color,
                                     shrinkA=2, shrinkB=2))
        mx, my = (p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1]
        ax.text(mx, my, label, ha="center", va="center", fontsize=7.5,
                color="#444444", style="italic")

    # Left-to-right dataflow, with the telemetry loop routed underneath so
    # that no two arrows cross.
    box(0.25, 3.55, 2.45, 1.15,
        "Task Generator\n(Poisson, $\\lambda$ = %.0f/s)" % C.ARRIVAL_RATE,
        "#eef3fa")
    box(3.75, 3.15, 2.75, 1.95, "Q-Learning\nBroker Agent\n"
        "$Q(s,a)$,  $\\epsilon$-greedy", "#e3f1e4")
    box(7.55, 3.15, 2.25, 1.95, "Simulation\nEnvironment\n(5 surrogates)",
        "#fdf1dd")
    box(3.75, 0.75, 2.75, 1.15, "State Observer\n(heartbeat + discretise)",
        "#eef3fa")

    arrow((2.70, 4.12), (3.75, 4.12), "task")
    arrow((6.50, 4.60), (7.55, 4.60), "action $a_t$", off=(0, 0.2))
    arrow((7.55, 3.65), (6.50, 3.65), "reward $r_t$", off=(0, -0.26))

    # environment -> down -> left -> state observer
    ax.add_patch(FancyArrowPatch((8.65, 3.15), (8.65, 1.32), arrowstyle="-",
                                 lw=1.1, color="#333333", shrinkA=2, shrinkB=0))
    arrow((8.65, 1.32), (6.50, 1.32), "CPU / memory / RTT", off=(0, 0.22))
    arrow((5.12, 1.90), (5.12, 3.15), "discretised state $s_t$", off=(1.05, 0))

    ax.text(5.0, 5.75, "Architecture of the Q-Learning based "
            "surrogate-selection framework",
            ha="center", fontsize=9, fontweight="bold")
    return _save(fig, "fig1_architecture.png")


# ==========================================================================
# Fig 2 - convergence
# ==========================================================================


def fig_convergence(history, summary):
    ep = [h["episode"] for h in history]
    rew = [h["mean_reward"] for h in history]
    eps = [h["epsilon"] for h in history]
    fail = [h["failure_rate"] for h in history]
    w = 10

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))

    ax = axes[0]
    ax.plot(ep, rew, color="#2e7d32", alpha=0.28, lw=0.9,
            label="reward / task (per episode)")
    ax.plot(ep[w - 1:], _moving(rew, w), color="#1b5e20", lw=2.0,
            label=f"moving average ({w} episodes)")
    for name in ("Random", "WSR-Tuned"):
        ax.axhline(summary["evaluation"][name]["mean_reward"], ls=":",
                   color=COLORS[name], lw=1.6, label=f"{name} (static)")
    ax.set_xlabel("training episode")
    ax.set_ylabel("average reward per task")
    ax.set_title("(a) Learning curve and convergence")
    floor = min(min(rew), summary["evaluation"]["WSR-Tuned"]["mean_reward"])
    ax.set_ylim(floor - 0.26, max(rew) + 0.04)
    ax2 = ax.twinx()
    ax2.plot(ep, eps, color="#8e24aa", lw=1.2, ls="--")
    ax2.set_ylabel("exploration rate $\\epsilon$", color="#8e24aa")
    ax2.tick_params(axis="y", labelcolor="#8e24aa")
    ax2.grid(False)
    ax.legend(loc="lower right", fontsize=7.2, framealpha=0.9)

    ax = axes[1]
    ax.plot(ep, fail, color="#c62828", alpha=0.3, lw=0.9)
    ax.plot(ep[w - 1:], _moving(fail, w), color="#b71c1c", lw=2.0,
            label=f"moving average ({w} episodes)")
    ax.axhline(summary["evaluation"]["Random"]["failure_rate"], ls=":",
               color=COLORS["Random"], lw=1.6, label="Random (static)")
    ax.set_xlabel("training episode")
    ax.set_ylabel("task failure rate (%)")
    ax.set_title("(b) Failure rate during training")
    ax.legend(loc="upper right", fontsize=7.2)
    return _save(fig, "fig2_convergence.png")


# ==========================================================================
# Fig 3 - head-to-head comparison
# ==========================================================================


def fig_comparison(summary):
    ev = summary["evaluation"]
    specs = [
        ("mean_reward", "average reward per task", "(a) Reward per task  (higher is better)"),
        ("failure_rate", "task failure rate (%)", "(b) Task failure rate  (lower is better)"),
        ("avg_completion_ms", "avg. completion time (ms)", "(c) Completion time  (lower is better)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.5))
    for ax, (key, ylab, title) in zip(axes, specs):
        vals = [ev[p][key] for p in POLICY_ORDER]
        errs = [ev[p][key + "_ci"] for p in POLICY_ORDER]
        bars = ax.bar(range(len(POLICY_ORDER)), vals, yerr=errs, capsize=3,
                      color=[COLORS[p] for p in POLICY_ORDER],
                      edgecolor="#2b2b2b", lw=0.6)
        ax.set_xticks(range(len(POLICY_ORDER)))
        ax.set_xticklabels(POLICY_ORDER, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=9.2)
        span = max(abs(v) for v in vals)
        for b, v in zip(bars, vals):
            up = v >= 0
            ax.text(b.get_x() + b.get_width() / 2,
                    v + (0.045 if up else -0.045) * span,
                    f"{v:.1f}" if key == "avg_completion_ms" else f"{v:.2f}",
                    ha="center",
                    va="bottom" if up else "top", fontsize=7.5,
                    fontweight="bold")
        if key == "mean_reward":
            ax.set_ylim(min(vals) * 1.25, 0)
        else:
            ax.set_ylim(0, max(vals) * 1.20)
    fig.suptitle("Q-Learning broker vs. static baselines "
                 f"({C.EVAL_SEEDS} unseen scenarios x {C.EVAL_TASKS:,} tasks, "
                 "error bars = 95% CI)", fontsize=9.5, y=1.04)
    return _save(fig, "fig3_comparison.png")


# ==========================================================================
# Fig 4 - which surrogates each policy chooses, and why tasks fail
# ==========================================================================


def fig_selection(summary):
    ev = summary["evaluation"]
    names = [s.name for s in C.SURROGATES]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))

    ax = axes[0]
    bottom = np.zeros(len(POLICY_ORDER))
    for j, nm in enumerate(names):
        vals = np.array([ev[p]["picks_pct"][j] for p in POLICY_ORDER])
        ax.bar(range(len(POLICY_ORDER)), vals, bottom=bottom, label=nm,
               color=SURR_COLORS[j], edgecolor="white", lw=0.6)
        for i, v in enumerate(vals):
            if v > 7:
                ax.text(i, bottom[i] + v / 2, f"{v:.0f}%", ha="center",
                        va="center", fontsize=7, color="white",
                        fontweight="bold")
        bottom += vals
    ax.set_xticks(range(len(POLICY_ORDER)))
    ax.set_xticklabels(POLICY_ORDER, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("share of tasks dispatched (%)")
    ax.set_ylim(0, 100)
    ax.set_title("(a) Where each broker sends its tasks")
    ax.legend(fontsize=7, ncol=3, loc="lower center",
              bbox_to_anchor=(0.5, -0.62))

    ax = axes[1]
    labels = {"cpu": "CPU head-room", "mem": "memory head-room",
              "disconnect": "surrogate disconnected"}
    cols = {"cpu": "#c62828", "mem": "#ef6c00", "disconnect": "#6a1b9a"}
    bottom = np.zeros(len(POLICY_ORDER))
    for cause in ("cpu", "mem", "disconnect"):
        vals = np.array([100.0 * ev[p]["causes"][cause]
                         / sum(ev[p]["causes"].values()) for p in POLICY_ORDER])
        ax.bar(range(len(POLICY_ORDER)), vals, bottom=bottom,
               label=labels[cause], color=cols[cause], edgecolor="white", lw=0.6)
        bottom += vals
    for i, v in enumerate(bottom):
        ax.text(i, v + 0.15, f"{v:.2f}%", ha="center", fontsize=7.5,
                fontweight="bold")
    ax.set_xticks(range(len(POLICY_ORDER)))
    ax.set_xticklabels(POLICY_ORDER, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("tasks failed (%)")
    ax.set_ylim(0, bottom.max() * 1.55)
    ax.set_title("(b) Why tasks failed")
    ax.legend(fontsize=7, loc="upper right")
    fig.suptitle("Decision profile of each broker", fontsize=9.5,
                 y=1.03)
    return _save(fig, "fig4_selection.png")


# ==========================================================================
# Fig 5 - what the agent actually learnt
# ==========================================================================


def fig_policy(agent):
    names = [s.name for s in C.SURROGATES]
    lvl = ["low", "med", "high"]
    states = sorted(agent.counts, key=lambda s: -agent.counts[s])[:14]

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2),
                             gridspec_kw={"width_ratios": [1.35, 1]})

    # ---- (a) Q-table of the most frequently visited states ----
    ax = axes[0]
    mat = np.array([agent.q[s] for s in states])
    im = ax.imshow(mat, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(states)))
    ax.set_yticklabels(["(" + ",".join(lvl[i] for i in s) + ")" for s in states],
                       fontsize=6.6, family="monospace")
    ax.set_ylabel("state = CPU load level of (S0,S1,S2,S3,S4)", fontsize=8)
    for i in range(mat.shape[0]):
        best = int(np.argmax(mat[i]))
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                    fontsize=6.2,
                    fontweight="bold" if j == best else "normal",
                    color="black")
        ax.add_patch(plt.Rectangle((best - 0.5, i - 0.5), 1, 1, fill=False,
                                   ec="#111111", lw=1.8))
    ax.set_title("(a) Learnt Q-values (14 most visited states);\n"
                 "boxed cell = greedy action", fontsize=9)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="Q(s,a)")

    # ---- (b) greedy action as a function of S0's load ----
    ax = axes[1]
    share = np.zeros((3, len(names)))
    for s, cnt in agent.counts.items():
        if s not in agent.q:
            continue
        share[s[0], int(np.argmax(agent.q[s]))] += cnt
    tot = share.sum(axis=1, keepdims=True)
    share = 100.0 * share / np.maximum(tot, 1)
    bottom = np.zeros(3)
    for j, nm in enumerate(names):
        ax.bar(range(3), share[:, j], bottom=bottom, label=nm,
               color=SURR_COLORS[j], edgecolor="white", lw=0.6)
        for i in range(3):
            if share[i, j] > 8:
                ax.text(i, bottom[i] + share[i, j] / 2, f"{share[i, j]:.0f}%",
                        ha="center", va="center", fontsize=7.5, color="white",
                        fontweight="bold")
        bottom += share[:, j]
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"S0 load\n{l}" for l in lvl])
    ax.set_ylabel("share of greedy decisions (%)")
    ax.set_ylim(0, 100)
    ax.set_title("(b) The learnt policy is state-dependent:\n"
                 "S0 is used only while it is idle", fontsize=9)
    ax.legend(fontsize=7, ncol=2, loc="lower center",
              bbox_to_anchor=(0.5, -0.46))
    fig.suptitle("Inspecting the trained Q-table", fontsize=9.5,
                 y=1.02)
    return _save(fig, "fig5_policy.png")


# ==========================================================================
# Fig 6 - adaptation to a non-stationary network
# ==========================================================================


def fig_shock(shock):
    step = shock["shock_step"]
    w = 400
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6))

    for ax, (key, ylab, title, scale) in zip(axes, [
            ("success", "failure rate (%), rolling window",
             "(a) Failure rate around the shock", True),
            ("reward", "reward per task, rolling window",
             "(b) Reward per task around the shock", False)]):
        for p in POLICY_ORDER:
            y = np.asarray(shock["series"][p][key], dtype=float)
            if scale:
                y = 100.0 * (1.0 - y)
            m = _moving(y, w)
            ax.plot(np.arange(len(m)) + w, m, lw=1.5, color=COLORS[p], label=p)
        ax.axvline(step, color="#111111", ls="--", lw=1.4)
        ax.annotate("S1 silently starts\ndropping 35% of tasks",
                    xy=(step, ax.get_ylim()[1]),
                    xytext=(step + 0.03 * len(y), ax.get_ylim()[1]),
                    fontsize=7.2, va="top", ha="left",
                    arrowprops=dict(arrowstyle="->", lw=0.9, color="#111111"))
        ax.set_xlabel("task index")
        ax.set_ylabel(ylab)
        ax.set_title(title)
    axes[0].legend(fontsize=7.2, loc="upper left", ncol=2)
    fig.suptitle("Online adaptation to an unobservable degradation "
                 f"(rolling window = {w} tasks)", fontsize=9.5, y=1.04)
    return _save(fig, "fig6_shock.png")


# ==========================================================================
# Fig 7 - state-space ablation
# ==========================================================================


def fig_ablation(summary, history, hist_full):
    ab = summary["ablation"]
    ql = summary["evaluation"]["Q-Learning"]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.4))

    ax = axes[0]
    ax.plot([h["episode"] for h in history],
            [h["states_visited"] for h in history],
            color="#2e7d32", lw=1.8, label="compact state ($3^5$)")
    ax.plot([h["episode"] for h in hist_full],
            [h["states_visited"] for h in hist_full],
            color="#c62828", lw=1.8, label="full state ($3^{15}$)")
    ax.set_yscale("log")
    ax.set_xlabel("training episode")
    ax.set_ylabel("distinct states visited (log scale)")
    ax.set_title("(a) State-space growth")
    ax.legend(fontsize=7.5)

    ax = axes[1]
    labels = ["compact\n$3^5$ = 243", "full\n$3^{15}$ = 14.3M"]
    vals = [ql["mean_reward"], ab["mean_reward"]]
    errs = [ql["mean_reward_ci"], ab["mean_reward_ci"]]
    ax.bar(labels, vals, yerr=errs, capsize=3,
           color=["#2e7d32", "#c62828"], edgecolor="#2b2b2b", lw=0.6)
    ax.axhline(summary["evaluation"]["Random"]["mean_reward"], ls=":",
               color=COLORS["Random"], lw=1.6, label="Random")
    for i, v in enumerate(vals):
        ax.text(i, v - 0.06 * abs(min(vals)), f"{v:.2f}", ha="center",
                va="top", fontsize=8, fontweight="bold")
    ax.set_ylabel("average reward per task")
    ax.set_title("(b) Reward after the same\ntraining budget")
    ax.legend(fontsize=7.5, loc="lower left")

    ax = axes[2]
    vals = [ql["failure_rate"], ab["failure_rate"]]
    errs = [ql["failure_rate_ci"], ab["failure_rate_ci"]]
    ax.bar(labels, vals, yerr=errs, capsize=3,
           color=["#2e7d32", "#c62828"], edgecolor="#2b2b2b", lw=0.6)
    ax.axhline(summary["evaluation"]["Random"]["failure_rate"], ls=":",
               color=COLORS["Random"], lw=1.6, label="Random")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.12, f"{v:.2f}%", ha="center", fontsize=8,
                fontweight="bold")
    ax.set_ylabel("task failure rate (%)")
    ax.set_title("(c) Failure rate")
    ax.legend(fontsize=7.5)

    fig.suptitle("Why the state had to be compressed: "
                 "the curse of dimensionality, measured", fontsize=9.5, y=1.04)
    return _save(fig, "fig7_ablation.png")


# ==========================================================================
# Fig 8 - the run itself (terminal output)
# ==========================================================================


def fig_console(console_text, max_lines=42):
    """Render the captured terminal output, split so each part fits a page."""
    all_lines = console_text.rstrip().splitlines()
    chunks = [all_lines[i:i + max_lines]
              for i in range(0, len(all_lines), max_lines)]
    os.makedirs(FIG, exist_ok=True)
    paths = []
    for k, lines in enumerate(chunks, start=1):
        fs, ls = 7.2, 1.30                  # point size, line spacing
        h = max_lines * fs * ls / 72.0 + 0.32   # same height for every part
        fig = plt.figure(figsize=(8.2, h), facecolor="#13161b")
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_facecolor("#13161b")
        ax.axis("off")
        ax.grid(False)
        ax.text(0.015, 0.985, chr(10).join(lines), family="monospace",
                fontsize=fs, color="#d6e2d8", va="top", ha="left",
                linespacing=ls)
        if len(chunks) > 1:
            ax.text(0.985, 0.012, f"part {k} of {len(chunks)}",
                    family="monospace", fontsize=6, color="#6f7d72",
                    ha="right", va="bottom")
        name = f"fig8_console_{k}.png"
        path = os.path.join(FIG, name)
        fig.savefig(path, facecolor="#13161b", bbox_inches="tight")
        plt.close(fig)
        print(f"    {name}")
        paths.append(path)
    return paths


# ==========================================================================
# Fig 9 - the environment itself (sanity / illustration)
# ==========================================================================


def fig_environment():
    from edge_env import Scenario
    sc = Scenario(400, seed=4242)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.3))

    ax = axes[0]
    for j, s in enumerate(C.SURROGATES):
        ax.plot(sc.cpu[:, j], lw=1.1, color=SURR_COLORS[j], label=s.name)
    ax.axhline(1 - C.CPU_HEADROOM_REQ, color="#111111", ls="--", lw=1.2)
    ax.text(5, 1 - C.CPU_HEADROOM_REQ + 0.015,
            "task fails above this CPU load", fontsize=7)
    ax.set_xlabel("task index")
    ax.set_ylabel("CPU utilisation $\\rho_s(t)$")
    ax.set_ylim(0, 1.30)
    ax.set_title("(a) AR(1) load dynamics of the five surrogates")
    ax.legend(fontsize=6.6, ncol=3, loc="upper center", framealpha=0.95)

    ax = axes[1]
    names = [s.name for s in C.SURROGATES]
    rho = np.array([s.cpu_mean for s in C.SURROGATES])
    t_mean = np.array([s.lat_mean / 1000 + s.speed_factor * C.SERVICE_CONST
                       / (1 - s.cpu_mean) for s in C.SURROGATES]) * 1000
    drop = np.array([100 * s.drop_prob for s in C.SURROGATES])
    x = np.arange(len(names))
    ax.bar(x - 0.2, t_mean, 0.4, color="#4e79a7",
           label="response time at mean load (ms)")
    ax.set_ylabel("response time (ms)", color="#4e79a7")
    ax.tick_params(axis="y", labelcolor="#4e79a7")
    ax2 = ax.twinx()
    ax2.bar(x + 0.2, drop, 0.4, color="#e15759",
            label="disconnection probability (%)")
    ax2.set_ylabel("disconnection probability (%)", color="#e15759")
    ax2.tick_params(axis="y", labelcolor="#e15759")
    ax2.grid(False)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=7.5)
    ax.set_title("(b) Heterogeneity: speed and reliability are LATENT")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")
    fig.suptitle("The simulated edge network", fontsize=9.5, y=1.04)
    return _save(fig, "fig9_environment.png")


# ==========================================================================
# Fig 10 - control experiment
# ==========================================================================


def fig_control(summary):
    main = summary["evaluation"]
    ctrl = summary["control_transparent"]
    shown = ["Random", "WSR-Tuned", "Q-Learning"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), sharey=True)

    for ax, (data, title) in zip(axes, [
            (main, "(a) Real network\n(speed & reliability are latent)"),
            (ctrl, "(b) Control network\n(every relevant factor is observable)")]):
        vals = [data[p]["mean_reward"] for p in shown]
        bars = ax.bar(shown, vals, color=[COLORS[p] for p in shown],
                      edgecolor="#2b2b2b", lw=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v - 0.04,
                    f"{v:.2f}", ha="center", va="top", fontsize=8,
                    fontweight="bold")
        ax.set_ylim(min(vals) * 1.33, 0)
        ax.set_title(title, fontsize=9)
        ax.set_xticks(range(len(shown)))
        ax.set_xticklabels(shown, rotation=15, ha="right", fontsize=8)
    axes[0].set_ylabel("average reward per task")

    g_main = ((main["Q-Learning"]["mean_reward"] - main["WSR-Tuned"]["mean_reward"])
              / abs(main["WSR-Tuned"]["mean_reward"]) * 100)
    g_ctrl = ctrl["gap_vs_wsr_tuned_pct"]
    axes[0].text(0.5, 0.035, f"Q-Learning advantage: {g_main:+.0f}%",
                 transform=axes[0].transAxes, ha="center", fontsize=8.5,
                 fontweight="bold",
                 bbox=dict(fc="#e3f1e4", ec="#2e7d32", boxstyle="round,pad=0.3"))
    axes[1].text(0.5, 0.035, f"Q-Learning advantage: {g_ctrl:+.0f}%",
                 transform=axes[1].transAxes, ha="center", fontsize=8.5,
                 fontweight="bold",
                 bbox=dict(fc="#f3f3f3", ec="#777777", boxstyle="round,pad=0.3"))
    fig.suptitle("Control experiment: the advantage comes from the "
                 "factors a snapshot cannot see", fontsize=9.5, y=1.04)
    return _save(fig, "fig10_control.png")


# ==========================================================================


def make_all(summary, history, hist_full, shock, agent, console_text):
    print("\n  generating figures:")
    paths = {
        "control": fig_control(summary),
        "architecture": fig_architecture(),
        "environment": fig_environment(),
        "convergence": fig_convergence(history, summary),
        "comparison": fig_comparison(summary),
        "selection": fig_selection(summary),
        "policy": fig_policy(agent),
        "shock": fig_shock(shock),
        "ablation": fig_ablation(summary, history, hist_full),
        "console": fig_console(console_text),
    }
    return paths
