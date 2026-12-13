"""Report figures for the ft-gemma track. Every number is copied from ft_gemma_final_report_v2.md (v2.1).

    python scripts/make_report_figures.py --out ../figures
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, MUTED, GRID = "#0f172a", "#475569", "#e2e8f0"
BASE, RUN1, RUN2, RUN3, SFT, CAP = "#64748b", "#93c5fd", "#3b82f6", "#1e40af", "#f59e0b", "#10b981"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#cbd5e1", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titleweight": "bold", "axes.axisbelow": True, "axes.titlesize": 12})


def header(fig, title, sub):
    fig.text(0.03, 0.955, title, fontsize=19, weight="bold", color=INK)
    fig.text(0.03, 0.918, sub, fontsize=11, color=MUTED)


def takeaway(fig, label, lines, y=0.02, h=0.12):
    fig.patches.append(FancyBboxPatch((0.025, y), 0.95, h, boxstyle="round,pad=0.004,rounding_size=0.01",
                                      transform=fig.transFigure, fc="#0f172a", ec="none"))
    fig.text(0.04, y + h - 0.03, label, color="#38bdf8", weight="bold", fontsize=12, va="top")
    fig.text(0.13, y + h - 0.03, "\n".join(lines), color="#f1f5f9", fontsize=10.2, va="top", linespacing=1.55)


def box(ax, x, y, w, h, title, bold, body, ec, fc, tc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02", ec=ec, fc=fc, lw=1.6))
    ax.text(x + 0.03, y + h - 0.022, title, color=tc, weight="bold", fontsize=11.5, va="top")
    ax.text(x + 0.03, y + h - 0.060, bold, color=INK, weight="bold", fontsize=9.3, va="top")
    ax.text(x + 0.03, y + h - 0.090, body, color=MUTED, fontsize=8.4, va="top", linespacing=1.35)


def forest(ax, rows, xlabel, ref=0.0):
    """rows: (label, est, lo, hi, color)"""
    for i, (lab, est, lo, hi, c) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([lo, hi], [y, y], color=c, lw=2.4, solid_capstyle="round")
        ax.plot(est, y, "o", ms=9, color=c, mec="white", mew=1.2, zorder=3)
        sig = lo > ref or hi < ref
        fmt = (lambda v: f"{v:+,.0f}") if max(abs(lo), abs(hi)) >= 100 else (lambda v: f"{v:+.1f}")
        ax.text(1.02, y, (f"{fmt(est)}  [{fmt(lo)}, {fmt(hi)}]" if lo != hi else f"{fmt(est)}  (raw, confounded)"), transform=ax.get_yaxis_transform(), fontsize=8.8,
                va="center", ha="left", color=INK, weight="bold" if sig and lo != hi else "normal")
    ax.axvline(ref, color="#dc2626", ls=":", lw=1.2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=9.3, color=INK)
    ax.set_xlabel(xlabel, fontsize=9.5)
    ax.grid(axis="x", color=GRID)
    ax.set_ylim(-0.6, len(rows) - 0.3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig_setup(out):
    fig = plt.figure(figsize=(17, 10))
    header(fig, "Gemma-4-26B-A4B as a terminal coding agent: setup and results",
           "Halo 1.3.0 · HF Jobs (2× H200) + Modal per-episode sandboxes · LoRA · 45 held-out Harbor tasks from 4 unseen "
           "repos · total spend ~$290 · 0 held-out tasks in training")
    ax = fig.add_axes([0.025, 0.17, 0.40, 0.72]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0.0, 0.985, "Training pipeline & evaluation protocol", fontsize=13.5, weight="bold", color=INK, va="top")
    stages = [
        ("Environment: halo-harbor-env (our contribution)", "Harbor/UltraTerminal task → Halo AsyncNativeToolUse env",
         "219 validated tasks (oracle = 1, no-op = 0) · 4 tools: bash/read/write/edit\nper-episode Modal sandbox from the task image · task's own verifier grades",
         "#94a3b8", "#f8fafc", "#334155"),
        ("Stage 1: online GRPO, runs 1-2", "28 + 13 steps × 32 episodes · LoRA r64 q/k/v/o",
         "solve + 0.1·efficiency − 0.2·tokens · batch-std advantage scaling\nheld-out: 28.1% / 33.3% vs base 34.4% (both n.s.)",
         "#3b82f6", "#eff6ff", "#1d4ed8"),
        ("Stage 2: inference-time baselines (no training)", "reasoning effort low · per-turn thinking caps 1,024 / 2,048",
         "cap 2,048: tokens −14%, solve and tool calls unchanged → the one clear win\neffort 'low': no effect on Gemma 4 (−2% tokens)",
         "#10b981", "#ecfdf5", "#047857"),
        ("Stage 3: rejection-sampling SFT", "696 own episodes → shortest passing, test-running solve per task",
         "606 per-turn rows, 35 tasks · LoRA r128 attention + dense MLP (148.7M)\nheld-out: +3.9 tool calls, +0.8 test runs, −21% false success",
         "#f59e0b", "#fffbeb", "#b45309"),
        ("Stage 4: GRPO run 3 (redesigned reward)", "per-group scaling · efficiency on solves only · KL 0.04 · 76 tasks",
         "all-pass share of gradient 2-3% → 13-19% · adapter moved 2.8x run 2\nstopped after 9 steps: no change vs base on the same tasks",
         "#1e40af", "#eef2ff", "#1e3a8a"),
    ]
    h, gap, y = 0.150, 0.033, 0.935
    for i, s in enumerate(stages):
        y -= h
        box(ax, 0.0, y, 0.97, h, *s)
        if i < len(stages) - 1:
            ax.annotate("", (0.485, y - gap + 0.004), (0.485, y - 0.004),
                        arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.4))
        y -= gap

    # A: solve rates
    a = fig.add_axes([0.55, 0.60, 0.42, 0.26])
    rows = [("No-op patch (floor)", 0, "#cbd5e1", ""), ("Base", 34.4, BASE, "31/90"), ("GRPO run 1", 28.1, RUN1, "25/89"),
            ("GRPO run 2", 33.3, RUN2, "30/90"), ("", None, None, ""), ("Base, cap 2,048", 34.4, BASE, "62/180*"),
            ("SFT v2, cap 2,048", 34.1, SFT, "61/179*")]
    for i, (lab, v, c, n) in enumerate(rows):
        y = len(rows) - 1 - i
        if v is None:
            continue
        a.barh(y, v, color=c, height=0.62)
        a.text(v + 0.8, y, f"{v:.1f}%  ({n})" if n else f"{v:.0f}%", va="center", fontsize=9, color=INK, weight="bold")
    a.set_yticks(range(len(rows))); a.set_yticklabels([r[0] for r in rows][::-1], fontsize=9.5, color=INK)
    a.text(52, 5.0, "eval 12-07\n45 tasks × 2 seeds", fontsize=8.5, color=MUTED, va="center")
    a.text(52, 0.5, "eval 12-12\n45 tasks × 4 seeds\n(graded: 40.0 vs 43.6)", fontsize=8.5, color=MUTED, va="center")
    a.axhline(2, color=GRID, lw=1)
    a.set_xlim(0, 70); a.grid(axis="x", color=GRID); a.set_xlabel("Strict solve rate (%) on held-out tasks", fontsize=9.5)
    a.set_title("A. Held-out solve rate: no training stage beat base", loc="left", color=INK)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)

    # B: paired diffs
    b = fig.add_axes([0.62, 0.31, 0.25, 0.20])
    forest(b, [("GRPO run 1 − base", -6.7, -15.6, 1.1, RUN1), ("GRPO run 2 − base", -1.1, -5.6, 3.3, RUN2),
               ("Cap 2,048 − no cap (graded)", 4, -3, 13, CAP), ("SFT v2 − base (graded)", 3.6, -2, 11, SFT)],
           "Paired per-task difference in solve rate, pts (95% bootstrap CI)")
    b.set_title("B. Solve-rate changes are all inside noise (run-to-run spread ~6 pts)", loc="left", color="#047857",
                fontsize=11.5)

    cards = [("Cap 2,048 (no training)", "−1,992 tokens / episode", "[−3,423, −663] · −14% · solve, calls unchanged", CAP),
             ("SFT v2 behaviour", "+3.9 tool calls [+3.0, +4.8]", "+0.8 test runs · false success 52 → 41 (−21%)", SFT),
             ("GRPO run 3 (9 steps)", "+1.6 calls [−0.5, +3.9]", "vs base, same tasks · ‖ΔW‖ 2.8x run 2", RUN3)]
    for i, (t, big, small, c) in enumerate(cards):
        x0 = 0.445 + i * 0.178
        fig.patches.append(FancyBboxPatch((x0, 0.165), 0.168, 0.085, boxstyle="round,pad=0.003,rounding_size=0.008",
                                          transform=fig.transFigure, fc="white", ec=c, lw=1.6))
        fig.text(x0 + 0.008, 0.232, t, fontsize=9, weight="bold", color=INK)
        fig.text(x0 + 0.008, 0.205, big, fontsize=11.5, weight="bold", color=c)
        fig.text(x0 + 0.008, 0.180, small, fontsize=7.6, color=MUTED)
    takeaway(fig, "Takeaway:", [
        "No training stage changed the held-out solve rate (all paired CIs include 0). The one clear efficiency win needs no training:",
        "a 2,048-token per-turn thinking cap cuts ~2K tokens per episode at equal solve rate. Rejection-sampling SFT changed behaviour",
        "measurably, but towards thoroughness (more test runs, fewer false 'done' claims), not brevity.  * strict = time-outs scored 0."],
        y=0.025, h=0.10)
    fig.savefig(out / "ftgemma_1_setup_results.png", dpi=150, facecolor="white"); plt.close(fig)


def fig_efficiency(out):
    fig = plt.figure(figsize=(17, 8.6))
    header(fig, "Gemma-4-26B-A4B on Harbor: token & tool-call efficiency",
           "Multi-turn agent (up to 30 turns, 4 tools) · arms compared only on the same server, same job, same tasks · "
           "paired bootstrap 95% CIs")
    # A: cap sweep
    a = fig.add_axes([0.05, 0.25, 0.25, 0.57])
    arms = ["No cap", "Cap 2,048", "Cap 1,024"]
    tok, calls, solve = [14.4, 12.5, 11.3], [16.5, 16.7, 18.9], [42.7, 46.7, 43.3]
    bars = a.bar(arms, tok, color=[BASE, CAP, "#6ee7b7"], width=0.6)
    for bb, t, s in zip(bars, tok, solve):
        a.text(bb.get_x() + bb.get_width() / 2, t + 0.25, f"{t:.1f}K\n(solve {s:.1f}%)", ha="center", fontsize=9,
               color=INK, weight="bold")
    a.set_ylim(0, 19); a.set_ylabel("Mean tokens per episode (K)"); a.grid(axis="y", color=GRID)
    a2 = a.twinx(); a2.plot(arms, calls, "D-", color="#dc2626", ms=8, lw=2); a2.set_ylim(10, 21)
    a2.set_ylabel("Tool calls per episode", color="#dc2626")
    for i, c in enumerate(calls):
        a2.text(i, c - 0.75, f"{c} calls", color="#dc2626", fontsize=9, weight="bold", ha="center")
    a.set_title("A. Thinking-cap sweep (base, eval 12-09)\nfewer tokens; at 1,024 the model acts more instead", loc="left",
                color=INK)
    for s in ("top",):
        a.spines[s].set_visible(False); a2.spines[s].set_visible(False)

    # B: paired deltas
    b = fig.add_axes([0.47, 0.25, 0.15, 0.57])
    forest(b, [("Cap 2,048 − no cap", -1992, -3423, -663, CAP), ("Cap 1,024 − no cap", -3278, -4584, -2011, "#6ee7b7"),
               ("GRPO run 2 − base", -385, -1483, 713, RUN2), ("SFT v2 − base (cap 2,048)", 880, 60, 1790, SFT),
               ("Run 3 steps 5-9 − base\n(solved, same tasks)", 1368, -245, 3029, RUN3)],
           "Δ tokens per episode")
    b.set_title("B. Paired token change", loc="left", color=INK)
    c = fig.add_axes([0.77, 0.25, 0.12, 0.57])
    forest(c, [("Cap 2,048 − no cap", 0.2, -1.1, 1.5, CAP), ("Cap 1,024 − no cap", 2.4, 0.5, 4.3, "#6ee7b7"),
               ("GRPO run 2 − base", -0.32, -1.62, 1.01, RUN2), ("SFT v2 − base", 3.9, 3.0, 4.8, SFT),
               ("Run 3 steps 5-9 − base\n(solved, same tasks)", 1.6, -0.5, 3.9, RUN3)], "Δ tool calls per episode")
    c.set_yticklabels([]); c.set_title("C. Paired tool-call change", loc="left", color=INK)
    takeaway(fig, "Takeaway:", [
        "Bold = CI excludes 0. Only the 2,048 cap is a free efficiency win: −2.0K tokens with tool calls unchanged (+0.2).",
        "Capping harder (1,024) trades thinking for actions (+2.4 calls). SFT on the model's own test-running solves made episodes",
        "longer (+3.9 calls, +880 tokens). No GRPO run produced a significant token or call reduction."], y=0.03, h=0.115)
    fig.savefig(out / "ftgemma_2_efficiency.png", dpi=150, facecolor="white"); plt.close(fig)


def fig_diagnosis(out):
    fig = plt.figure(figsize=(17, 9.4))
    header(fig, "Why GRPO did not move Gemma-4-26B-A4B: four measurements",
           "From 1,600 saved training rollouts (runs 1-3), adapter weights, and 90 held-out base episodes")
    # A: advantage mass
    a = fig.add_axes([0.05, 0.56, 0.40, 0.29])
    lab = ["Run 1\n(batch scaling)", "Run 2\n(batch scaling)", "Run 3 reward\nreplayed on run 1", "Run 3\n(actual, 9 steps)"]
    v = [2.3, 3.0, 19, 13]
    bars = a.bar(lab, v, color=[RUN1, RUN2, "#a5b4fc", RUN3], width=0.6)
    for bb, x in zip(bars, v):
        a.text(bb.get_x() + bb.get_width() / 2, x + 0.5, f"{x:g}%", ha="center", weight="bold", color=INK)
    a.set_ylim(0, 24); a.set_ylabel("% of |advantage| mass"); a.grid(axis="y", color=GRID)
    a.set_title("A. Share of the gradient from all-pass groups (the only efficiency-only signal)", loc="left",
                color=INK, fontsize=11.5)
    # B: adapter delta
    b = fig.add_axes([0.56, 0.56, 0.41, 0.29])
    lab = ["Run 1 (28 steps,\nlr 3e-6)", "Run 2 (13 steps,\nlr 1e-5)", "Run 3 ckpt 5\n(5 steps, lr 5e-5)"]
    v = [0.0053, 0.0120, 0.0340]
    bars = b.bar(lab, v, color=[RUN1, RUN2, RUN3], width=0.55)
    for bb, x in zip(bars, v):
        b.text(bb.get_x() + bb.get_width() / 2, x + 0.0008, f"{x:.4f}", ha="center", weight="bold", color=INK)
    b.set_ylim(0, 0.042); b.set_ylabel("Attention ‖ΔW‖"); b.grid(axis="y", color=GRID)
    b.set_title("B. How far the LoRA actually moved the weights", loc="left", color=INK)
    # C: run 3 raw vs controlled
    c = fig.add_axes([0.15, 0.20, 0.22, 0.26])
    forest(c, [("Raw curve: steps 5-9 − 1-4", 29.5, 29.5, 29.5, "#94a3b8"),
               ("Steps 1-4 − base, same tasks", -15, -30, -2, RUN1), ("Steps 5-9 − base, same tasks", -2, -15, 10, RUN3)],
           "Δ solve rate, pts")
    c.set_title("C. Run 3: the raw training curve was task mix", loc="left", color=INK)
    c.text(29.5, 2.35, "different tasks each step\n(no overlap between halves)", fontsize=8.2, color=MUTED, ha="center")
    c.set_xlim(-35, 40)
    # D: failure modes
    d = fig.add_axes([0.62, 0.20, 0.35, 0.26])
    cats = ["Solved", "Time limit,\nalready edited", "Wrong fix,\nclaimed success", "Time limit,\nno edit yet"]
    v = [31, 25, 24, 10]; cols = [CAP, "#fbbf24", "#ef4444", "#fcd34d"]
    bars = d.barh(cats[::-1], v[::-1], color=cols[::-1], height=0.6)
    for bb, x in zip(bars, v[::-1]):
        d.text(x + 0.5, bb.get_y() + bb.get_height() / 2, f"{x}/90", va="center", weight="bold", color=INK)
    d.set_xlim(0, 38); d.grid(axis="x", color=GRID); d.set_xlabel("Base-model held-out episodes (eval 12-07)")
    d.set_title("D. Where base episodes end: 39% hit wall-clock limits", loc="left", color=INK)
    for ax in (a, b, d):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    takeaway(fig, "Diagnosis:", [
        "(A) Batch-level std scaling shrank the efficiency signal ~35x: all-pass groups carried only 2-3% of the gradient. Per-group scaling",
        "fixed that (13-19%). (B) Runs 1-2 barely touched the weights; run 3 moved them 2.8x more in fewer steps. (C) But a raw early-vs-late",
        "curve is confounded when each step draws new tasks: per task vs base, run 3 changed nothing yet. (D) 39% of episodes end on time",
        "limits, so evals partly measure server load. Lesson: gate on per-task comparisons to base, with a fixed task subset per step."],
        y=0.02, h=0.13)
    fig.savefig(out / "ftgemma_3_diagnosis.png", dpi=150, facecolor="white"); plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--out", default="figures")
    out = Path(p.parse_args().out); out.mkdir(parents=True, exist_ok=True)
    fig_setup(out); fig_efficiency(out); fig_diagnosis(out)
    print("wrote", *sorted(out.glob("ftgemma_*.png")))
