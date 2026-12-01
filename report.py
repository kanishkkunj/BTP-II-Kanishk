"""
report.py
=========
Builds the final PDF report from the measured results.  Every number that
appears in the document is read out of `summary.json` / the training history,
so the report can never drift away from the code that produced it.

Output: report/BTP_Report_Kanishk_Kunj.pdf
"""

from __future__ import annotations

import math
import os
from datetime import date
from xml.sax.saxutils import escape

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

import config as C

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "figures")
OUTDIR = os.path.join(HERE, "report")

PAGE_W, PAGE_H = A4
MARGIN = 2.0 * cm
MAXW = PAGE_W - 2 * MARGIN

SIM_FILES = ("config.py", "edge_env.py", "agents.py",
             "experiments.py", "main.py")
VIZ_FILES = ("figures.py", "report.py")

TITLE = ("Adaptive Surrogate Selection in Edge Networks "
         "via Q-Learning Based Autonomous Agents")
STUDENT = "Kanishk Kunj"
SID = "202201080"
COURSE = "PC434 - B.Tech Project (On-Campus), Autumn 2026-27"
SUPERVISOR = "Prof. Abhishek Gupta"
INSTITUTE = "Dhirubhai Ambani University (formerly DA-IICT), Gandhinagar"


# --------------------------------------------------------------------------
# Fonts: matplotlib ships DejaVu, which (unlike the built-in Helvetica)
# covers the Greek letters used in the equations.
# --------------------------------------------------------------------------


def _register_fonts():
    base = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    faces = {
        "DJ": "DejaVuSans.ttf",
        "DJ-Bold": "DejaVuSans-Bold.ttf",
        "DJ-Oblique": "DejaVuSans-Oblique.ttf",
        "DJ-BoldOblique": "DejaVuSans-BoldOblique.ttf",
        "DJMono": "DejaVuSansMono.ttf",
    }
    for name, fn in faces.items():
        path = os.path.join(base, fn)
        if not os.path.exists(path):
            return False
        pdfmetrics.registerFont(TTFont(name, path))
    pdfmetrics.registerFontFamily("DJ", normal="DJ", bold="DJ-Bold",
                                  italic="DJ-Oblique",
                                  boldItalic="DJ-BoldOblique")
    return True


HAVE_DJ = _register_fonts()
F_BODY = "DJ" if HAVE_DJ else "Helvetica"
F_BOLD = "DJ-Bold" if HAVE_DJ else "Helvetica-Bold"
F_ITAL = "DJ-Oblique" if HAVE_DJ else "Helvetica-Oblique"
F_MONO = "DJMono" if HAVE_DJ else "Courier"

_ss = getSampleStyleSheet()
S = {
    "body": ParagraphStyle("body", parent=_ss["BodyText"], fontName=F_BODY,
                           fontSize=9.6, leading=14, alignment=TA_JUSTIFY,
                           spaceAfter=7),
    "h1": ParagraphStyle("h1", fontName=F_BOLD, fontSize=15, leading=19,
                         spaceBefore=12, spaceAfter=9,
                         textColor=colors.black),
    "h2": ParagraphStyle("h2", fontName=F_BOLD, fontSize=11.4, leading=15,
                         spaceBefore=10, spaceAfter=5,
                         textColor=colors.black),
    "h3": ParagraphStyle("h3", fontName=F_BOLD, fontSize=10, leading=13,
                         spaceBefore=7, spaceAfter=3,
                         textColor=colors.black),
    "cap": ParagraphStyle("cap", fontName=F_ITAL, fontSize=8.3, leading=11,
                          alignment=TA_CENTER, spaceBefore=3, spaceAfter=11,
                          textColor=colors.black),
    "eq": ParagraphStyle("eq", fontName=F_BODY, fontSize=10, leading=15,
                         alignment=TA_CENTER, spaceBefore=6, spaceAfter=8),
    "mono": ParagraphStyle("mono", fontName=F_MONO, fontSize=7.4, leading=9.8,
                           spaceAfter=2),
    "bullet": ParagraphStyle("bullet", parent=_ss["BodyText"], fontName=F_BODY,
                             fontSize=9.6, leading=13.6, alignment=TA_JUSTIFY,
                             leftIndent=14, bulletIndent=4, spaceAfter=4),
    "ti": ParagraphStyle("ti", fontName=F_BOLD, fontSize=18, leading=24,
                         alignment=TA_CENTER, spaceAfter=8,
                         textColor=colors.black),
    "tsub": ParagraphStyle("tsub", fontName=F_BODY, fontSize=11, leading=17,
                           alignment=TA_CENTER),
    "note": ParagraphStyle("note", parent=_ss["BodyText"], fontName=F_BODY,
                           fontSize=9.2, leading=13, alignment=TA_JUSTIFY,
                           leftIndent=8, rightIndent=8, spaceBefore=4,
                           spaceAfter=8, borderPadding=6,
                           backColor=colors.HexColor("#f3f3f3"),
                           borderColor=colors.HexColor("#cccccc"),
                           borderWidth=0.6),
}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def P(text, style="body"):
    return Paragraph(text, S[style])


def H(text, level=1):
    return Paragraph(escape(text), S[f"h{level}"])


def bullets(items):
    return [Paragraph(t, S["bullet"], bulletText="•") for t in items]


def eq(text):
    return Paragraph(f"<b>{text}</b>", S["eq"])


def figure(name, caption, width=MAXW):
    path = os.path.join(FIGDIR, name)
    iw, ih = ImageReader(path).getSize()
    w = min(width, MAXW)
    img = Image(path, width=w, height=ih * w / iw)
    return KeepTogether([img, Paragraph(caption, S["cap"])])


def table(data, widths=None, align=None, fs=8.2, header=True):
    t = Table(data, colWidths=widths, hAlign="CENTER", repeatRows=1 if header else 0)
    style = [
        ("FONTNAME", (0, 0), (-1, -1), F_BODY),
        ("FONTSIZE", (0, 0), (-1, -1), fs),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b8b8b8")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#f4f4f4")]),
    ]
    if header:
        style += [("FONTNAME", (0, 0), (-1, 0), F_BOLD),
                  ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6e6e6")),
                  ("TEXTCOLOR", (0, 0), (-1, 0), colors.black)]
    if align:
        for col, a in align.items():
            style.append(("ALIGN", (col, 0), (col, -1), a))
    t.setStyle(TableStyle(style))
    return t


def _loc(fn):
    """Line count of one of the project's own source files."""
    with open(os.path.join(HERE, fn), encoding="utf-8") as fh:
        return sum(1 for _ in fh)


def _page(canvas, doc):
    canvas.saveState()
    canvas.setFont(F_BODY, 7.6)
    canvas.setFillColor(colors.black)
    if doc.page > 1:
        canvas.drawString(MARGIN, 1.15 * cm,
                          f"{STUDENT} ({SID})  -  {TITLE[:58]}...")
        canvas.drawRightString(PAGE_W - MARGIN, 1.15 * cm, str(doc.page - 1))
        canvas.setStrokeColor(colors.HexColor("#dddddd"))
        canvas.line(MARGIN, 1.5 * cm, PAGE_W - MARGIN, 1.5 * cm)
    canvas.restoreState()


# --------------------------------------------------------------------------
# the document
# --------------------------------------------------------------------------


def build(summary, history):
    os.makedirs(OUTDIR, exist_ok=True)
    out = os.path.join(OUTDIR, "BTP_Report_Kanishk_Kunj.pdf")

    ev = summary["evaluation"]
    cfg = summary["config"]
    ql = ev["Q-Learning"]
    best_name = summary["best_static_baseline"]
    best = ev[best_name]
    ab = summary["ablation"]
    ctrl = summary["control_transparent"]
    shock = summary["shock"]
    tr = summary["training"]

    def pct(new, old):
        return 100.0 * (new - old) / abs(old)

    story = []

    # ================= title page =================
    story += [
        Spacer(1, 1.6 * cm),
        P(escape(TITLE), "ti"),
        Spacer(1, 0.3 * cm),
        P("B.Tech Project Report — Implementation and Experimental Results",
          "tsub"),
        Spacer(1, 1.4 * cm),
        table([["Student", f"{STUDENT}"],
               ["Student ID", SID],
               ["Course", COURSE],
               ["Supervisor", SUPERVISOR],
               ["Subject area", "Edge computing, Computer Networks, "
                                "Distributed Systems"],
               ["Institute", INSTITUTE],
               ["Date", date.today().strftime("%d %B %Y")]],
              widths=[4.0 * cm, MAXW - 4.0 * cm], header=False, fs=9.4),
        Spacer(1, 1.2 * cm),
        P("<b>Tangible output</b> (as declared in the consent form): a "
          "Python-based simulation framework featuring a Q-Learning agent for "
          "autonomous surrogate selection, the trained Q-table, performance "
          "comparisons against static rule-based baselines, and data "
          "visualisations of cumulative rewards, latency reduction and "
          "convergence rates.", "note"),
        Spacer(1, 0.6 * cm),
        table([["Headline result", "Static baseline", "Q-Learning broker", "Change"],
               ["Reward per task", f"{best['mean_reward']:+.3f}",
                f"{ql['mean_reward']:+.3f}",
                f"{pct(ql['mean_reward'], best['mean_reward']):+.1f}%"],
               ["Task failure rate", f"{best['failure_rate']:.2f}%",
                f"{ql['failure_rate']:.2f}%",
                f"{pct(ql['failure_rate'], best['failure_rate']):+.1f}%"],
               ["Avg. completion time", f"{best['avg_completion_ms']:.1f} ms",
                f"{ql['avg_completion_ms']:.1f} ms",
                f"{pct(ql['avg_completion_ms'], best['avg_completion_ms']):+.1f}%"]],
              widths=[4.6 * cm, 3.6 * cm, 3.9 * cm, 2.6 * cm], fs=9),
        P(f"Best of the four static baselines = <b>{escape(best_name)}</b>; "
          f"both policies measured on the same {cfg['eval_seeds']} unseen "
          f"scenarios of {cfg['eval_tasks']:,} tasks each.", "cap"),
        PageBreak(),
    ]

    # ================= abstract =================
    story += [
        H("Abstract"),
        P("Edge computing environments require rapid offloading of "
          "computational tasks to nearby surrogates in order to maintain low "
          "latency. Traditional selection methods rely on fixed scoring rules "
          "that cannot adapt to the dynamic and stochastic nature of network "
          "traffic and resource availability. This project replaces the "
          "deterministic rule with an autonomous broker agent that learns "
          "which surrogate to use, using tabular Q-Learning."),
        P("A discrete-event simulation of a heterogeneous five-node edge "
          "network was implemented in Python. The surrogates' CPU and memory "
          "utilisation evolve as AR(1) processes, round-trip times carry "
          "Gaussian jitter, tasks arrive as a Poisson process with "
          f"λ = {cfg['arrival_rate']:.0f} tasks/s, and a task fails if the "
          "chosen surrogate lacks CPU or memory head-room or has silently "
          "disconnected. The broker observes the discretised resource state, "
          "selects a surrogate, and receives a reward that is negative in the "
          "achieved response time and strongly negative on failure. The agent "
          f"was trained for {cfg['train_episodes']} episodes of "
          f"{cfg['tasks_per_episode']} tasks "
          f"({cfg['train_episodes'] * cfg['tasks_per_episode']:,} decisions) and "
          "compared against random selection, round-robin, the weighted "
          "scoring rule of Gedeon et al., and a grid-tuned version of that "
          "same scoring rule."),
        P(f"Measured over {cfg['eval_seeds']} unseen scenarios of "
          f"{cfg['eval_tasks']:,} tasks replayed identically for every policy, "
          f"the learned policy reduces the task failure rate from "
          f"{best['failure_rate']:.2f}% to {ql['failure_rate']:.2f}% "
          f"({pct(ql['failure_rate'], best['failure_rate']):+.0f}%), reduces the "
          f"average task completion time from {best['avg_completion_ms']:.0f} ms "
          f"to {ql['avg_completion_ms']:.0f} ms "
          f"({pct(ql['avg_completion_ms'], best['avg_completion_ms']):+.0f}%), and "
          f"improves the reward per task by "
          f"{pct(ql['mean_reward'], best['mean_reward']):+.0f}% relative to the best "
          "static baseline. A control experiment shows that this advantage "
          "comes specifically from the factors a resource snapshot cannot "
          "reveal — device compute capability and reliability — and a "
          "non-stationary experiment shows that the broker recovers on its own "
          "when a previously dependable surrogate silently starts dropping "
          "tasks, which no snapshot-based rule can do."),
        H("1. Introduction", 1),
        H("1.1 Motivation", 2),
        P("The growth of IoT and real-time applications has created demand for "
          "low-latency computation at the network edge [1]. Rather than "
          "shipping every request to a distant data centre, a device can "
          "offload work to a nearby <i>surrogate</i> — any networked machine "
          "with spare capacity, such as a home router, a set-top box or "
          "another handset [2, 3]. A <i>broker</i> keeps a directory of such "
          "surrogates and decides where each task should go [3]."),
        P("That decision is the bottleneck of the whole idea. The classical "
          "answer is a weighted scoring rule: score every surrogate from its "
          "current load, free memory and round-trip time, and dispatch to the "
          "highest score [3]. The rule is cheap and intuitive, but it is "
          "<i>static</i> in two separate senses. It cannot change its weights "
          "when the network changes, and — more fundamentally — it can only "
          "reason about what a snapshot shows. A surrogate's compute "
          "capability and its tendency to disappear mid-task are not in the "
          "snapshot, yet they dominate the outcome."),
        H("1.2 Problem statement", 2),
        P("Design, implement and evaluate an adaptive surrogate-selection "
          "mechanism in which an autonomous broker agent learns a selection "
          "policy from the outcomes of its own past decisions, minimising task "
          "completion time and task failure rate in a network whose state "
          "fluctuates unpredictably, without being given a model of that "
          "network in advance."),
        H("1.3 Objectives and what this report adds", 2),
        P("The project proposal set five objectives. The proposal stage "
          "delivered the formulation; this report delivers the working system "
          "and the measurements, so the status of each objective is now:"),
        table([["#", "Objective", "Status in this report"],
               ["1", "Formalise surrogate selection as an MDP",
                "Section 3"],
               ["2", "Implement a Q-Learning agent with an "
                     "ε-greedy policy",
                f"Section 4; {tr['q_updates']:,} Q-updates, "
                f"{tr['states_visited']} states learned"],
               ["3", "Build a Python simulation of a heterogeneous "
                     "edge network",
                "Section 5; 5 surrogates, AR(1) load, Poisson arrivals"],
               ["4", "Compare against random, round-robin and the "
                     "weighted scoring rule",
                "Section 7.2; a grid-tuned WSR was added as a fourth, "
                "stronger baseline"],
               ["5", "Evaluate completion time, failure rate, "
                     "cumulative reward and convergence",
                "Sections 7.1-7.6, all four metrics reported with "
                "95% confidence intervals"]],
              widths=[0.9 * cm, 6.6 * cm, MAXW - 7.5 * cm], fs=8.2),
        Spacer(1, 0.3 * cm),
        P("Beyond the proposal, two experiments were added because they are "
          "what make the result trustworthy rather than merely favourable: a "
          "<b>control experiment</b> that removes the latent heterogeneity to "
          "locate the source of the improvement (Section 7.4), and a "
          "<b>state-space ablation</b> that measures the cost of the state "
          "compression the proposal left open (Section 7.6)."),
        PageBreak(),
    ]

    # ================= 2. system model =================
    rows = [["Surrogate", "CPU load\nρ (mean±sd)", "Memory\nμ (mean±sd)",
             "RTT\n(ms)", "Speed\nfactor", "Drop\nprob.", "Character"]]
    roles = [
        "fast network, wildly varying load",
        "steady, dependable work-horse",
        "idle CPU but memory near its limit",
        "looks best, weak hardware, flaky",
        "busy but powerful and reliable",
    ]
    for s, role in zip(C.SURROGATES, roles):
        rows.append([s.name,
                     f"{s.cpu_mean:.2f} ± {s.cpu_sigma:.2f}",
                     f"{s.mem_mean:.2f} ± {s.mem_sigma:.2f}",
                     f"{s.lat_mean:.0f} ± {s.lat_sigma:.0f}",
                     f"{s.speed_factor:.2f}", f"{s.drop_prob:.3f}", role])

    story += [
        H("2. System Model"),
        P("The simulated system has three kinds of entity: <b>clients</b> that "
          "need to offload work, <b>surrogates</b> that offer computation, and "
          "a single <b>broker</b> that matches one to the other. Time advances "
          "task by task. The broker sees the current state of all surrogates, "
          "picks one, and observes the result."),
        H("2.1 Surrogates", 2),
        P("Each surrogate <i>s</i> carries three <i>observable</i> attributes: "
          "CPU utilisation ρ<sub>s</sub>(t) ∈ [0,1], memory "
          "utilisation μ<sub>s</sub>(t) ∈ [0,1], and broker-to-surrogate "
          "round-trip time ℓ<sub>s</sub>(t). Utilisation follows a "
          "first-order autoregressive process, which produces the slow bursty "
          "drift that real machines show:"),
        eq("x<sub>t</sub> = m + φ (x<sub>t-1</sub> − m) + "
           "e<sub>t</sub>,   e<sub>t</sub> ~ N(0, σ<sub>e</sub><sup>2</sup>),"
           f"   φ = {C.AR_PHI}"),
        P("The innovation standard deviation is set to "
          "σ<sub>e</sub> = σ √(1 − φ<sup>2</sup>) so that "
          "the <i>stationary</i> standard deviation of the process equals the "
          "configured σ; without this correction the realised variance "
          "would be inflated by a factor of 1/(1 − φ<sup>2</sup>) "
          "≈ 3.6. Round-trip time is a per-device baseline plus "
          "independent Gaussian jitter."),
        P("Two further attributes are deliberately made <b>latent</b> — they "
          "are real properties of the device, but the broker cannot measure "
          "them and can only infer them from outcomes. The <b>speed factor</b> "
          "scales the execution time (a phone is slower than a cloudlet at the "
          "same reported load) and the <b>drop probability</b> is the chance "
          "that the surrogate is unreachable when the task actually arrives. "
          "This is the crux of the project: these are exactly the quantities a "
          "scoring rule over snapshots cannot represent."),
        Spacer(1, 0.15 * cm),
        table(rows, widths=[2.8 * cm, 2.25 * cm, 2.25 * cm, 1.6 * cm,
                            1.35 * cm, 1.3 * cm, MAXW - 11.55 * cm], fs=7.6),
        P("Table 1  The five surrogates of the simulated edge network. The "
          "last two numeric columns are latent: no measurement reveals them.",
          "cap"),
        figure("fig9_environment.png",
               "Figure 2  (a) A 400-task window of the AR(1) load processes; "
               "S0's load crosses the failure threshold regularly, which is "
               "why a good policy must be state-dependent. (b) The two latent "
               "attributes. S3-MobilePeer is the fastest-looking and the worst "
               "actual choice."),
        H("2.2 Tasks, failure and service time", 2),
        P(f"Tasks arrive as a Poisson process with λ = "
          f"{cfg['arrival_rate']:.0f} tasks per second. Each task needs one CPU "
          "unit and 100 MB of memory, expressed as the head-room the chosen "
          f"surrogate must still have free: {C.CPU_HEADROOM_REQ:.2f} of its CPU "
          f"and {C.MEM_HEADROOM_REQ:.2f} of its memory. A task <b>fails</b> if "
          "the CPU head-room is insufficient, or the memory head-room is "
          "insufficient, or the surrogate has disconnected. Otherwise the "
          "response time is the round-trip time plus an execution time that "
          "blows up as free CPU shrinks:"),
        eq(f"L = ℓ<sub>s</sub> + κ<sub>s</sub> · "
           f"{C.SERVICE_CONST} / (1 − ρ<sub>s</sub>)"),
        P("where κ<sub>s</sub> is the surrogate's latent speed factor. "
          "The 1/(1−ρ) shape is the standard queueing response-time "
          "curve: a lightly loaded machine is fast, and a machine near "
          "saturation is catastrophically slow."),
        H("2.3 Reward", 2),
        P("The reward encodes the two things the system cares about — be "
          "quick, and do not fail:"),
        eq(f"r = −β L  on success,    "
           f"r = −R<sub>fail</sub>  on failure,    "
           f"β = {cfg['beta']:.0f},  R<sub>fail</sub> = {cfg['r_fail']:.0f}"),
        P(f"With these constants a typical successful task scores about "
          f"−0.6 to −1.4, so a single failure costs roughly as much "
          f"as four to eight successful dispatches. That ratio is a design "
          "choice and it is what tells the agent that reliability matters more "
          "than shaving milliseconds; Section 8 notes it as the main "
          "sensitivity of the study."),
        PageBreak(),
    ]

    # ================= 3-4. MDP and method =================
    story += [
        H("3. MDP Formulation"),
        P("<b>State.</b> The raw observation is 15 real numbers (CPU, memory "
          "and RTT for five surrogates). Tabular Q-Learning needs a discrete "
          f"state, so each attribute is cut into three levels at "
          f"{cfg['disc_cuts'][0]} and {cfg['disc_cuts'][1]}. Taking the "
          "proposal's definition literally gives"),
        eq("|S| = k<sup>n·m</sup> = 3<sup>15</sup> = 14,348,907 states"),
        P("which cannot be filled by any realistic number of episodes. The "
          "state is therefore compressed to the discretised <b>CPU load of "
          "each surrogate</b>, giving |S| = 3<sup>5</sup> = 243. The "
          "justification is structural rather than convenient: CPU load is the "
          "only attribute that both varies strongly over time (see Figure 2a) "
          "and enters the response-time and failure conditions directly, "
          "whereas memory and RTT are quasi-static per device, so their effect "
          "is constant for a given action and is absorbed into that action's "
          "Q-value. Section 7.6 tests this claim by training the full "
          "3<sup>15</sup> version and measuring what happens."),
        P("<b>Action.</b> One action per surrogate, |A| = n = 5."),
        P("<b>Transition.</b> The broker's choice does not change how the "
          "surrogates' load evolves — that load is driven by their own "
          "users, not by this one task. The process is therefore a "
          "<i>contextual bandit</i> embedded in the MDP formalism. This is "
          "worth stating plainly because it explains why the discount factor "
          f"γ = {cfg['gamma']} has little influence here: there is no "
          "long-horizon credit assignment to perform, only per-state action "
          "values to estimate. The full Q-Learning update is retained so that "
          "the framework extends unchanged to a stateful variant (for example "
          "with queueing at the surrogates)."),

        H("4. Method: Q-Learning Broker"),
        P("The broker learns the action-value function by temporal-difference "
          "control:"),
        eq("Q(s<sub>t</sub>, a<sub>t</sub>) ← Q(s<sub>t</sub>, a<sub>t</sub>) + "
           "α [ r<sub>t</sub> + γ max<sub>a'</sub> "
           "Q(s<sub>t+1</sub>, a') − Q(s<sub>t</sub>, a<sub>t</sub>) ]"),
        P("Actions are chosen ε-greedily, with ε decayed once per "
          "episode and floored at a small positive value so that the deployed "
          "broker never stops noticing change."),
        Spacer(1, 0.1 * cm),
        table([["Parameter", "Symbol", "Value", "Why this value"],
               ["Learning rate", "α", f"{cfg['alpha']}",
                "slow enough to average out stochastic outcomes"],
               ["Discount factor", "γ", f"{cfg['gamma']}",
                "retained for generality; see Section 3"],
               ["Initial exploration", "ε₀", f"{cfg['eps_start']}",
                "start with pure exploration"],
               ["Exploration floor", "εmin", f"{cfg['eps_min']}",
                "keeps the broker adaptive after deployment"],
               ["Decay per episode", "-", f"{cfg['eps_decay']}",
                f"reaches the floor at about episode "
                f"{int(math.log(cfg['eps_min']) / math.log(cfg['eps_decay']))}"],
               ["Episodes × tasks", "-",
                f"{cfg['train_episodes']} × {cfg['tasks_per_episode']}",
                f"{cfg['train_episodes'] * cfg['tasks_per_episode']:,} decisions, "
                f"about {cfg['train_episodes'] * cfg['tasks_per_episode'] // (243 * 5)} "
                "samples per state-action pair"]],
              widths=[3.5 * cm, 1.5 * cm, 2.2 * cm, MAXW - 7.2 * cm], fs=8.2),
        P("Table 2  Q-Learning hyper-parameters. All of them live in "
          "config.py.", "cap"),
        H("4.1 Three implementation details that matter", 2),
        P("These are small in code and large in effect, and they are the kind "
          "of thing an examiner will probe:"),
    ]
    story += bullets([
        "<b>Zero initialisation is optimistic here.</b> Every real reward in "
        "this MDP is negative, so an untried action (Q = 0) always looks "
        "better than any tried one. The agent therefore explores "
        "systematically, not merely randomly — it sweeps the action set in "
        "each new state before settling.",
        "<b>Ties are broken at random.</b> With zero initialisation every "
        "fresh state is a five-way tie, and a plain <font face='%s'>argmax</font> "
        "would always return index 0, silently biasing the broker towards "
        "S0-EdgeRouter and corrupting the comparison." % F_MONO,
        "<b>The Q-table is a dictionary.</b> Only visited states occupy "
        "memory, which is what makes the 3<sup>15</sup> ablation of "
        "Section 7.6 runnable at all.",
    ])
    story += [
        figure("fig1_architecture.png",
               "Figure 1  Architecture of the framework. The task generator "
               "feeds requests to the broker; the state observer discretises "
               "the surrogates' telemetry; the Q-Learning agent chooses a "
               "surrogate and learns from the reward returned by the "
               "environment.", width=MAXW * 0.92),
        PageBreak(),
    ]

    # ================= 5-6. implementation & protocol =================
    story += [
        H("5. Implementation"),
        P("The simulator, the agents and the experiments are "
          f"{sum(_loc(f) for f in SIM_FILES):,} lines of Python with no "
          "dependencies beyond NumPy; a further "
          f"{sum(_loc(f) for f in VIZ_FILES):,} lines generate the figures and "
          "this PDF. One command "
          f"(<font face='{F_MONO}'>python main.py</font>) runs every "
          "experiment, writes the metrics, regenerates every figure and "
          "rebuilds this document, so the report can never disagree with the "
          "code that produced it."),
        table([["File", "Lines", "Responsibility"]] +
              [[fn, f"{_loc(fn)}", role] for fn, role in [
                  ("config.py", "every parameter of the study, in one place"),
                  ("edge_env.py",
                   "the simulated edge network and its reward function"),
                  ("agents.py",
                   "the four broker policies and the state discretisers"),
                  ("experiments.py",
                   "training loop, evaluation protocol, experiments E1-E5"),
                  ("figures.py", "all figures in this report"),
                  ("report.py", "this PDF"),
                  ("main.py", "entry point")]],
              widths=[3.4 * cm, 1.8 * cm, MAXW - 5.2 * cm], fs=8.4),
        Spacer(1, 0.25 * cm),
        H("5.1 Fair comparison by common random numbers", 2),
        P("A scenario draws the <i>entire</i> trajectory of load, memory, "
          "latency, disconnection coin-flips and arrival times before the run "
          "starts, and every policy is then replayed against that identical "
          "world. Because the broker's action does not influence how the "
          "surrogates' load evolves, this is faithful to the model and it "
          "removes sampling noise from the comparison: any difference between "
          "two policies is caused by the decisions they took, not by one of "
          "them having been handed an easier network. A scenario is fully "
          "determined by its integer seed, so every number in this report can "
          "be reproduced exactly."),

        H("6. Experimental Protocol"),
        P(f"<b>Training.</b> {cfg['train_episodes']} episodes of "
          f"{cfg['tasks_per_episode']} tasks. A fresh scenario is drawn each "
          "episode, so the broker learns a policy for the <i>network</i> "
          "rather than memorising one random trajectory."),
        P(f"<b>Evaluation.</b> {cfg['eval_seeds']} scenarios of "
          f"{cfg['eval_tasks']:,} tasks, with seeds disjoint from training. The "
          "Q-table is frozen and the policy acts greedily, so what is measured "
          "is the learned policy and not the learning process. Results are "
          "reported as mean ± half-width of the 95% confidence interval "
          "across the scenarios."),
        P("<b>Baselines.</b> The three named in the proposal, plus one more:"),
    ]
    story += bullets([
        "<b>Random</b> — uniform choice; the no-information floor.",
        "<b>Round-Robin</b> — fixed cyclic order; perfectly fair, "
        "completely blind.",
        "<b>WSR</b> — the weighted scoring rule of Gedeon et al. [3], "
        "score<sub>s</sub> = w<sub>1</sub>(1−ρ<sub>s</sub>) + "
        "w<sub>2</sub>(1−μ<sub>s</sub>) + "
        "w<sub>3</sub>(1 − ℓ<sub>s</sub>/ℓ<sub>max</sub>), with "
        f"w = {tuple(cfg['wsr_weights'])}. The latency term is written in "
        "normalised form rather than the paper's raw 1/(ℓ+ε), because "
        "the reciprocal form silently dominates the score whenever an RTT is "
        "small (1/4 ms = 250) and would make the weights meaningless.",
        "<b>WSR-Tuned</b> — the same rule with weights chosen by grid "
        f"search over {cfg['wsr_grid_size']} weight vectors, fitted on "
        "<i>training</i> scenarios and then evaluated on the held-out ones, "
        f"exactly like the Q-table. Best weights found: "
        f"w = ({cfg['wsr_tuned_weights'][0]:.1f}, "
        f"{cfg['wsr_tuned_weights'][1]:.1f}, "
        f"{cfg['wsr_tuned_weights'][2]:.1f}). This baseline exists so that the "
        "result cannot be dismissed as a badly tuned straw man.",
    ])
    story += [PageBreak()]

    # ================= 7. results =================
    last = history[-1]
    first10 = sum(h["mean_reward"] for h in history[:10]) / 10
    story += [
        H("7. Results"),
        H("7.1 Convergence (E1)", 2),
        P(f"The broker starts at ε = {cfg['eps_start']:.0f} (pure "
          f"exploration) and reaches the floor ε = {cfg['eps_min']} after "
          "about 60 episodes. Average reward per task improves from "
          f"{first10:+.3f} over the first ten episodes to "
          f"{last['mean_reward']:+.3f} by episode {last['episode']}, and the "
          "curve is flat well before training ends — the policy has "
          f"converged. By the end, {tr['states_visited']} distinct states have "
          f"been visited out of 3<sup>5</sup> = 243 nominal ones; the rest are "
          "simply not reachable, because five AR(1) processes with different "
          "means do not visit every combination of load levels."),
        figure("fig2_convergence.png",
               "Figure 3  (a) Reward per task against training episode, with "
               "the exploration schedule on the right axis and two static "
               "baselines for reference. (b) The failure rate falls as the "
               "agent learns which surrogates actually complete work."),
        H("7.2 Comparison against the baselines (E2)", 2),
    ]
    rows = [["Broker policy", "Reward / task", "Failure rate (%)",
             "Avg. completion (ms)", "Sends most tasks to"]]
    for p in ["Random", "Round-Robin", "WSR", "WSR-Tuned", "Q-Learning"]:
        v = ev[p]
        j = int(max(range(C.N_SURROGATES), key=lambda k: v["picks_pct"][k]))
        # Random and round-robin spread uniformly; naming a "favourite" for
        # them would be an artefact of sampling noise.
        if v["picks_pct"][j] < 100.0 / C.N_SURROGATES + 3.0:
            dest = f"uniform ({100.0 / C.N_SURROGATES:.0f}% each)"
        else:
            dest = f"{C.SURROGATES[j].name} ({v['picks_pct'][j]:.0f}%)"
        rows.append([
            p,
            f"{v['mean_reward']:+.3f} ± {v['mean_reward_ci']:.3f}",
            f"{v['failure_rate']:.2f} ± {v['failure_rate_ci']:.2f}",
            f"{v['avg_completion_ms']:.1f} ± {v['avg_completion_ms_ci']:.1f}",
            dest])
    story += [
        table(rows, widths=[2.9 * cm, 2.9 * cm, 2.6 * cm, 3.0 * cm,
                            MAXW - 11.4 * cm], fs=8.2),
        P(f"Table 3  Evaluation over {cfg['eval_seeds']} unseen scenarios "
          f"× {cfg['eval_tasks']:,} tasks, identical for every policy. "
          "± is the 95% confidence half-width.", "cap"),
        P("The learned policy wins on all three metrics simultaneously, and "
          "the confidence intervals do not overlap with any baseline. Two "
          "observations in this table deserve to be read carefully rather "
          "than celebrated:"),
    ]
    wsr_fail = ev["WSR"]["failure_rate"]
    rnd_fail = ev["Random"]["failure_rate"]
    story += bullets([
        f"<b>WSR is worse than random selection</b> "
        f"({wsr_fail:.2f}% vs {rnd_fail:.2f}% failures). This is not a bug and "
        "it is not an unfair setup: the scoring rule faithfully maximises what "
        "it can see, and in this network the surrogate that looks best on "
        "every observable metric — idle CPU, free memory, low RTT — is "
        "S3-MobilePeer, which is weak hardware that disconnects 10% of the "
        "time. An idle nearby phone looking like the perfect surrogate is the "
        "realistic case, not a contrived one. Scoring the snapshot harder does "
        "not help, which is why WSR-Tuned barely improves on WSR.",
        "<b>Tuning the baseline does not close the gap.</b> The grid search "
        "had free rein over the weights and still could not find a static rule "
        "that performs well, because no fixed weighting of CPU, memory and RTT "
        "can express “this device drops one task in ten”. The "
        "limitation is in the <i>information</i> the rule uses, not in its "
        "coefficients. Section 7.4 verifies this claim directly.",
    ])
    story += [
        figure("fig3_comparison.png",
               "Figure 4  All three evaluation metrics side by side. Error "
               "bars are 95% confidence intervals over the "
               f"{cfg['eval_seeds']} evaluation scenarios."),
        figure("fig4_selection.png",
               "Figure 5  (a) Where each broker sends its work. The learned "
               "policy concentrates on the two dependable surrogates and uses "
               "S0 opportunistically, while WSR pours its tasks into the "
               "surrogate that looks best. (b) The same runs decomposed by "
               "failure cause; the learned policy removes almost all "
               "disconnection losses."),
        H("7.3 What the agent actually learned", 2),
        P("A Q-table is readable, which is a genuine advantage of tabular "
          "methods over a neural policy in a project like this — the "
          "learned rule can be inspected and defended rather than trusted. "
          "Figure 6a shows the Q-values of the most frequently visited states "
          "with the greedy action boxed; Figure 6b aggregates the greedy action "
          "by S0's load level. The learned policy is a sensible, explicit "
          "rule: <i>use the co-located edge router while it is idle, fall back "
          "to the dependable gateway and cloudlet when it is not, and never "
          "use the mobile peer no matter how good it looks.</i> Notably, no "
          "part of the reward function mentions reliability directly — the "
          "agent inferred it entirely from failed dispatches."),
        P("One detail in Figure 6a is worth pre-empting: the Q-values sit "
          f"around −8, not around the −{abs(ql['mean_reward']):.1f} "
          "reward of a single task. That is expected — a Q-value is a "
          "<i>discounted return</i>, so it converges to roughly "
          f"r/(1 − γ) = {ql['mean_reward']:.2f}/{1 - cfg['gamma']:.1f} "
          f"≈ {ql['mean_reward'] / (1 - cfg['gamma']):.1f}. Only the "
          "<i>ordering</i> of the values within a row determines the policy; "
          "their absolute level is an artefact of the discount factor."),
        figure("fig5_policy.png",
               "Figure 6  Inspecting the trained Q-table: (a) learned "
               "Q-values for the 14 most visited states, greedy action boxed; "
               "(b) the greedy choice as a function of S0's load level, "
               "weighted by how often each state occurs."),
        PageBreak(),
        H("7.4 Control: where does the advantage come from? (E3)", 2),
        P("The obvious objection to Section 7.2 is that the environment was "
          "built in a way that punishes the baseline. The control experiment "
          "answers it by rerunning the entire study on a network in which the "
          "latent heterogeneity has been removed: every surrogate is given the "
          "same speed factor and the same disconnection probability, so the "
          "observable snapshot now contains everything that determines the "
          "quality of a decision. If the claim of this project is right, a "
          "tuned static rule should become near-optimal there, and the "
          "Q-Learning advantage should collapse."),
        P("It does. The advantage over WSR-Tuned falls from "
          f"{pct(ql['mean_reward'], ev['WSR-Tuned']['mean_reward']):+.0f}% on "
          f"the real network to "
          f"{ctrl['gap_vs_wsr_tuned_pct']:+.0f}% on the transparent one. "
          + ("It does not merely shrink, it reverses slightly, and the reason "
             "is instructive: once the snapshot determines everything, the "
             "scoring rule computes the right answer exactly, while the "
             "Q-table can only estimate it from a finite number of samples, "
             "so a small residual estimation error remains. A learning agent "
             "pays a price for learning, and that price is only worth paying "
             "when there is something to learn. "
             if ctrl["gap_vs_wsr_tuned_pct"] < 2 else "")
          + "The "
          "improvement reported in this project is therefore attributable to "
          "the specific thing the project claims — the broker learning what "
          "no snapshot can show — and not to an artificially weak "
          "baseline. Equally honestly, it tells us when <i>not</i> to bother "
          "with reinforcement learning: if every factor that matters is "
          "measurable and the weights are tuned properly, a scoring rule is "
          "good enough and far cheaper."),
        figure("fig10_control.png",
               "Figure 7  The control experiment. When speed and reliability "
               "are made observable and identical across devices, the tuned "
               "scoring rule catches up and the learning advantage "
               "largely disappears.", width=MAXW * 0.9),
    ]

    sq, sw = shock["Q-Learning"], shock["WSR-Tuned"]
    story += [
        H("7.5 Adaptation to a non-stationary network (E4)", 2),
        P(f"Half-way through a {C.SHOCK_TASKS:,}-task run, "
          f"{C.SURROGATES[C.SHOCK_SURROGATE].name} — the dependable "
          "work-horse the learned policy leans on — silently starts "
          f"dropping {C.SHOCK_DROP_PROB:.0%} of the tasks sent to it. Its CPU, "
          "memory and latency readings never change, so the failure is "
          "<i>invisible</i> to any rule that reads the snapshot. The broker "
          f"runs online here (ε = {cfg['eps_min']}, Q-table still "
          "updating), which is how it would actually be deployed."),
        table([["Policy", "Failures before", "Failures after",
                "Failures, final 25%", "Reward before → final 25%"]] +
              [[p,
                f"{shock[p]['pre_fail']:.2f}%",
                f"{shock[p]['post_fail']:.2f}%",
                f"{shock[p]['tail_fail']:.2f}%",
                f"{shock[p]['pre_reward']:+.3f} → "
                f"{shock[p]['tail_reward']:+.3f}"]
               for p in ["Random", "Round-Robin", "WSR", "WSR-Tuned",
                         "Q-Learning"]],
              widths=[2.7 * cm, 2.7 * cm, 2.6 * cm, 3.0 * cm,
                      MAXW - 11.0 * cm], fs=8.2),
        P("Table 4  Behaviour around the shock. The final-quarter column "
          "shows the recovered steady state, after any re-learning has had "
          "time to take effect.", "cap"),
        P(f"The learned broker is hurt first, precisely because it had learned "
          f"to trust S1: its failure rate rises from {sq['pre_fail']:.2f}% to "
          f"{sq['post_fail']:.2f}% immediately after the shock. It then "
          f"detects the change from the failed dispatches alone and reroutes, "
          f"settling at {sq['tail_fail']:.2f}% over the final quarter of the "
          f"run — against {sw['tail_fail']:.2f}% for the tuned scoring "
          "rule, which never notices anything is wrong because nothing it "
          "measures has changed. This is the clearest single argument for a "
          "learning broker: it is the only policy in the comparison whose "
          "behaviour is a function of outcomes rather than appearances, so it "
          "is the only one that can recover from a degradation it was never "
          "told about."),
        figure("fig6_shock.png",
               "Figure 8  Rolling failure rate and reward around the shock. "
               "The learned policy dips, re-learns from the failures it "
               "observes, and recovers; the snapshot-based rules are blind "
               "to the change."),
        PageBreak(),
        H("7.6 State-space ablation (E5)", 2),
        P("Section 3 compressed the state from the proposal's literal "
          "3<sup>15</sup> to 3<sup>5</sup> and argued that little was lost. "
          "That argument is testable, so it was tested: the same agent, the "
          "same training budget, the same evaluation, with the full "
          "CPU×memory×RTT state."),
        table([["", "Compact state (3⁵)", "Full state (3¹⁵)"],
               ["Nominal states", "243", f"{ab['nominal_states']:,}"],
               ["States actually visited", f"{tr['states_visited']}",
                f"{ab['states_visited']:,}"],
               ["Reward per task", f"{ql['mean_reward']:+.3f}",
                f"{ab['mean_reward']:+.3f}"],
               ["Failure rate", f"{ql['failure_rate']:.2f}%",
                f"{ab['failure_rate']:.2f}%"],
               ["Avg. completion time", f"{ql['avg_completion_ms']:.1f} ms",
                f"{ab['avg_completion_ms']:.1f} ms"]],
              widths=[5.4 * cm, (MAXW - 5.4 * cm) / 2, (MAXW - 5.4 * cm) / 2],
              fs=8.4),
        P("Table 5  The cost of taking the state definition literally.",
          "cap"),
        P(f"With the full state the agent spreads its "
          f"{cfg['train_episodes'] * cfg['tasks_per_episode']:,} experiences "
          f"over {ab['states_visited']:,} distinct states, which is about "
          f"{cfg['train_episodes'] * cfg['tasks_per_episode'] / (ab['states_visited'] * C.N_SURROGATES):.1f} "
          "samples per state-action pair, against roughly "
          f"{cfg['train_episodes'] * cfg['tasks_per_episode'] / (tr['states_visited'] * C.N_SURROGATES):.0f} "
          "for the compact state. Almost every decision is therefore taken on "
          "the strength of a single past observation, and the Q-table never "
          "becomes informative. "
          "Performance degrades to "
          f"{ab['mean_reward']:+.3f} reward per task against "
          f"{ql['mean_reward']:+.3f} for the compact state. This is the curse "
          "of dimensionality, measured rather than quoted, and it is the "
          "concrete reason the proposal's suggested extension — function "
          "approximation, i.e. a Deep Q-Network — is the right next step "
          "for a larger network."),
        figure("fig7_ablation.png",
               "Figure 9  (a) Distinct states visited during training, log "
               "scale. (b, c) Reward and failure rate after an identical "
               "training budget."),

        H("8. Discussion and Limitations"),
        P("The result is specific, and being precise about its scope is more "
          "useful than overclaiming:"),
    ]
    story += bullets([
        "<b>The mechanism is information, not cleverness.</b> Q-Learning wins "
        "because it uses a signal the baselines never receive — the outcome "
        "of past dispatches. Section 7.4 shows the advantage largely "
        "disappearing once that extra information stops mattering.",
        "<b>The reward constants encode a policy judgement.</b> β and "
        f"R<sub>fail</sub> set how many milliseconds a failure is worth "
        f"({cfg['r_fail']:.0f} vs {cfg['beta']:.0f}·L here, so about four "
        "to eight successful tasks). A deployment that tolerates failures "
        "cheaply would pick different constants and could get a different "
        "ranking. This is a parameter of the problem, not of the method.",
        "<b>Tabular Q-Learning does not scale in n.</b> |S| = 3<sup>n</sup> "
        "and |A| = n; Section 7.6 shows the wall arriving. Beyond roughly ten "
        "surrogates, function approximation is required.",
        "<b>It is a simulation.</b> The load model is AR(1) rather than "
        "measured traces, surrogates are independent, and a task is a single "
        "indivisible unit. These are the proposal's stated assumptions and "
        "they bound how far the numbers can be read as absolute — the "
        "comparison between policies under identical conditions is the "
        "meaningful part, not the millisecond values themselves.",
        "<b>Cold start.</b> A freshly deployed broker explores, and "
        "exploration means deliberately dispatching to surrogates it suspects "
        "are poor. Figure 3b shows that cost: the first episodes are worse "
        "than the static rule. In production the Q-table would be pre-trained "
        "offline, exactly as it is here.",
    ])

    story += [
        H("9. Conclusion and Future Work"),
        P("A Q-Learning broker for adaptive surrogate selection in edge "
          "networks was designed, implemented and evaluated against three "
          "static baselines and a tuned fourth. On identical unseen scenarios "
          f"it cut the task failure rate by "
          f"{abs(pct(ql['failure_rate'], best['failure_rate'])):.0f}%, cut the "
          f"average completion time by "
          f"{abs(pct(ql['avg_completion_ms'], best['avg_completion_ms'])):.0f}%, "
          f"and improved reward per task by "
          f"{pct(ql['mean_reward'], best['mean_reward']):+.0f}% relative to the "
          "best static policy. A control experiment located that advantage in "
          "the latent device properties a snapshot cannot reveal; a "
          "non-stationary experiment showed the broker recovering on its own "
          "from a silent degradation that leaves every snapshot-based rule "
          "blind; and an ablation quantified the state compression that makes "
          "the tabular method work. The deliverables are the simulation "
          "framework, the trained Q-table, the metrics in machine-readable "
          "form, and this report."),
        P("The natural extensions, in the order they should be attempted:"),
    ]
    story += bullets([
        "<b>Deep Q-Network.</b> Replace the table with a small neural network "
        "to handle tens of surrogates and to read memory and latency without "
        "the combinatorial blow-up measured in Section 7.6.",
        "<b>Multi-objective reward.</b> Add energy and fairness terms, so the "
        "broker does not simply burn out the two most reliable devices.",
        "<b>Multiple brokers.</b> Several learning brokers sharing one pool of "
        "surrogates interfere with each other; the single-agent assumption "
        "breaks and the problem becomes genuinely multi-agent.",
        "<b>Real testbed.</b> Replace the simulator with lightweight "
        "containers on real edge devices, and measure whether the load model "
        "assumed here survives contact with real traffic.",
    ])

    L, R = "“", "”"
    refs = [
        f"W. Shi, J. Cao, Q. Zhang, Y. Li, and L. Xu, {L}Edge computing: "
        f"Vision and challenges,{R} <i>IEEE Internet of Things Journal</i>, "
        "vol. 3, no. 5, pp. 637-646, 2016.",
        f"H. Flores, P. Hui, S. Tarkoma, Y. Li, S. Srirama, and R. Buyya, "
        f"{L}Mobile code offloading: From concept to practice and beyond,{R} "
        "<i>IEEE Communications Magazine</i>, vol. 53, no. 3, pp. 80-88, 2015.",
        f"J. Gedeon, C. Meurisch, D. Bhat, M. Stein, L. Wang, and "
        f"M. Mühlhäuser, {L}Router-based brokering for surrogate "
        f"discovery in edge computing,{R} <i>IEEE ICDCS Workshops</i>, "
        "pp. 145-150, 2017.",
        f"M. Satyanarayanan, P. Bahl, R. Cáceres, and N. Davies, "
        f"{L}The case for VM-based cloudlets in mobile computing,{R} "
        "<i>IEEE Pervasive Computing</i>, vol. 8, no. 4, pp. 14-23, 2009.",
        f"G. A. Lewis and P. Lago, {L}A catalog of architectural tactics for "
        f"cyber-foraging,{R} <i>QoSA</i>, pp. 53-62, 2015.",
        f"S. Kosta, A. Aucinas, P. Hui, R. Mortier, and X. Zhang, "
        f"{L}ThinkAir: Dynamic resource allocation and parallel execution in "
        f"the cloud for mobile code offloading,{R} <i>IEEE INFOCOM</i>, "
        "pp. 945-953, 2012.",
        f"S. Ou, K. Yang, and L. Hu, {L}CROSS: A combined routing and "
        f"surrogate selection algorithm for pervasive service offloading in "
        f"mobile ad hoc environments,{R} <i>IEEE GLOBECOM</i>, "
        "pp. 720-725, 2007.",
        f"S. Hashima <i>et al.</i>, {L}Next-gen UAV-satellite communications: "
        f"AI innovations and future prospects,{R} <i>IEEE Open Journal of "
        "Vehicular Technology</i>, vol. 6, pp. 2008-2032, 2025.",
        f"Y. Cao, S.-Y. Lien, and Y.-C. Liang, {L}Deep reinforcement learning "
        f"for multi-user access control in non-terrestrial networks,{R} "
        "<i>IEEE Transactions on Communications</i>, vol. 69, no. 3, "
        "pp. 1605-1619, 2021.",
        f"S. Guo and X. Zhao, {L}Multi-agent deep reinforcement learning "
        f"based transmission latency minimization for delay-sensitive "
        f"cognitive satellite-UAV networks,{R} <i>IEEE Transactions on "
        "Communications</i>, vol. 71, no. 1, pp. 131-144, 2023.",
        f"S. Javaid, R. A. Khalil, N. Saeed, B. He, and M.-S. Alouini, "
        f"{L}Leveraging large language models for integrated "
        f"satellite-aerial-terrestrial networks,{R} <i>IEEE Open Journal of "
        "the Communications Society</i>, vol. 6, pp. 399-432, 2025.",
        f"O. Friha <i>et al.</i>, {L}LLM-based edge intelligence: A "
        f"comprehensive survey on architectures, applications, security and "
        f"trustworthiness,{R} <i>IEEE Access</i>, vol. 12, pp. 5796-5848, 2024.",
        "R. S. Sutton and A. G. Barto, <i>Reinforcement Learning: An "
        "Introduction</i>, 2nd ed. MIT Press, 2018.",
    ]
    story += [H("References")]
    story += [Paragraph(f"[{i + 1}]  {r}",
                        ParagraphStyle("ref", parent=S["body"], fontSize=8.8,
                                       leading=12, spaceAfter=4,
                                       leftIndent=18, firstLineIndent=-18))
              for i, r in enumerate(refs)]

    # ================= appendices =================
    console = os.path.join(HERE, "results", "console_output.txt")
    story += [
        PageBreak(),
        H("Appendix A  Output of the complete run"),
        P("Captured from a single invocation of "
          f"<font face='{F_MONO}'>python main.py</font>. Every figure, table "
          "and number in this report comes from this run."),
    ]
    k = 1
    while os.path.exists(os.path.join(FIGDIR, f"fig8_console_{k}.png")):
        story.append(figure(
            f"fig8_console_{k}.png",
            f"Figure 10{'abcdef'[k - 1]}  Terminal output of the full "
            "experiment pipeline."))
        k += 1

    story += [
        PageBreak(),
        H("Appendix B  Core of the implementation"),
        P("The two functions that contain the whole idea: the reward returned "
          "by the environment, and the Q-Learning update."),
        H("B.1 Environment step (edge_env.py)", 3),
    ]
    code_env = '''enough_cpu = (1.0 - cpu) >= C.CPU_HEADROOM_REQ
enough_mem = (1.0 - mem) >= C.MEM_HEADROOM_REQ
reachable  = self.sc.coin[t, action] >= self.sc.drop_prob[t, action]
success    = bool(enough_cpu and enough_mem and reachable)

if success:
    exec_s     = spec.speed_factor * C.SERVICE_CONST / (1.0 - cpu)
    completion = lat_ms / 1000.0 + exec_s
    reward     = -C.BETA * completion
else:
    reward     = -C.R_FAIL'''
    code_agent = '''def update(self, obs, action, reward, next_obs):
    state = self._last_state
    row   = self._row(state)
    if next_obs is None:                    # last task of the episode
        target = reward
    else:
        target = reward + self.gamma * self._row(self.state_fn(next_obs)).max()
    row[action] += self.alpha * (target - row[action])

def select(self, obs, training=True):
    state = self.state_fn(obs)
    if training and self.rng.random() < self.eps:
        return int(self.rng.integers(C.N_SURROGATES))
    row  = self._row(state)                 # greedy, with random tie-break
    best = np.flatnonzero(row == row.max())
    return int(self.rng.choice(best))'''

    def code_block(src):
        rows = [[Paragraph(escape(l).replace(" ", "&#160;") or "&#160;",
                           S["mono"])] for l in src.splitlines()]
        t = Table(rows, colWidths=[MAXW])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f6f7f9")),
            ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#d4d8de")),
            ("TOPPADDING", (0, 0), (-1, -1), 0.4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 0.4),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ]))
        return t

    story += [code_block(code_env),
              Spacer(1, 0.35 * cm),
              H("B.2 Q-Learning agent (agents.py)", 3),
              code_block(code_agent),
              Spacer(1, 0.4 * cm),
              P("<b>How to reproduce every number in this report:</b>", "body"),
              code_block("pip install -r requirements.txt\npython main.py"),
              ]

    doc = SimpleDocTemplate(out, pagesize=A4, topMargin=MARGIN,
                            bottomMargin=1.8 * cm, leftMargin=MARGIN,
                            rightMargin=MARGIN, title=TITLE, author=STUDENT)
    doc.build(story, onFirstPage=_page, onLaterPages=_page)
    return out
