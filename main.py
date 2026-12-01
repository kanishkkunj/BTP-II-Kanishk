"""
main.py
=======
Single entry point for the whole project.

    python main.py             # full run: experiments + figures + PDF report
    python main.py --quick     # fast smoke test (smaller budgets)
    python main.py --no-report # experiments + figures only

Everything it produces lands in  results/  figures/  report/
"""

from __future__ import annotations

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


class Tee:
    """Print to the terminal and keep a copy for the report appendix."""

    def __init__(self):
        self.lines = []

    def __call__(self, *parts):
        text = " ".join(str(p) for p in parts)
        self.lines.append(text)
        print(text)
        sys.stdout.flush()

    @property
    def text(self):
        return "\n".join(self.lines)


def main():
    ap = argparse.ArgumentParser(description="Adaptive surrogate selection "
                                             "in edge networks via Q-Learning")
    ap.add_argument("--quick", action="store_true",
                    help="short run, for checking the pipeline")
    ap.add_argument("--no-report", action="store_true",
                    help="skip PDF generation")
    args = ap.parse_args()

    import experiments
    import figures

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    log = Tee()
    t0 = time.time()

    summary, history, hist_full, shock, agent = experiments.run_all(
        log=log, quick=args.quick)
    log(f"\n  total simulation time: {time.time() - t0:.1f} s")

    with open(os.path.join(HERE, "results", "console_output.txt"), "w",
              encoding="utf-8") as fh:
        fh.write(log.text + "\n")

    figures.make_all(summary, history, hist_full, shock, agent, log.text)

    if not args.no_report:
        import report
        path = report.build(summary, history)
        print(f"\n  report written to  report/{os.path.basename(path)}")

    print(f"\n  finished in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
