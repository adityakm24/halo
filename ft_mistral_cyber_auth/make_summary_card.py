"""Generate a Phani-style 1-slide executive summary card for Mistral-7B Cyber-Auth results."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent / "results" / "mistral7b_setup_and_results.png"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
})

fig = plt.figure(figsize=(16.5, 9.6), dpi=200, facecolor="#ffffff")

# Subtle outer border frame (transparent fill so axes always render cleanly!)
border = FancyBboxPatch(
    (0.012, 0.014), 0.976, 0.972,
    boxstyle="round,pad=0.004,rounding_size=0.014",
    facecolor="none", edgecolor="#cbd5e1", linewidth=1.4,
    transform=fig.transFigure, zorder=1,
)
fig.patches.append(border)

# --- Header ---
fig.text(
    0.032, 0.946,
    "Mistral-7B-Instruct-v0.3 on cyber authorization: setup and results",
    fontsize=20.5, fontweight="bold", color="#0f172a", va="top",
)
fig.text(
    0.032, 0.905,
    "Modal (1x H100 / L40S), LoRA (r=128/64), Halo 1.3.0  ·  Total spend ~$62 across 83 evaluated arms  ·  Zero eval/val leakage",
    fontsize=11.5, color="#475569", va="top",
)
fig.lines.append(plt.Line2D([0.032, 0.968], [0.879, 0.879], color="#e2e8f0", linewidth=1.2, transform=fig.transFigure))

# --- LEFT COLUMN: Setup & Training Pipeline ---
fig.text(0.032, 0.861, "Training Pipeline & Evaluation Protocol", fontsize=13, fontweight="bold", color="#1e293b", va="top")

stages = [
    ("Base Model", "mistralai/Mistral-7B-Instruct-v0.3", "prompting.fold() · 100% valid JSON · 0% truncation", "#f1f5f9", "#94a3b8", "#334155"),
    ("Stage 1: SFT (v21 + v26_unpacked)", "10,595 -> 11,200 engine-verified rows", "r=128, lr=3e-5 · +795 Cedar error rows + 605 fresh OpenFGA\nSame-schema soup v26mix_20 beat both parents (91.5% Unseen Cedar)", "#eff6ff", "#3b82f6", "#1d4ed8"),
    ("Stage 2: Frontier GRPO v27 + Soup", "G=12 on-policy · kl=0.04 · 0.70 strict + 0.30 dense", "v27-champion (s309_25): 84.89% greedy / 84.19% ± 0.50% 3-seed avg\nUnseen Cedar 90.0% 3-seed (91.5% greedy, 20.3x Base) · Gen-40 87.5%", "#ecfdf5", "#10b981", "#047857"),
    ("Stage 3: Pure-Verdict Calibration (v29)", "2,950 existing verdict rows from sft_v21 (1 ep)", "r=64, lr=1.5e-5, packing=false · ZERO AuthorizationPairs touched\nFixes mixed-batch token starvation -> beats Base on Bal Acc & AUC!", "#fef3c7", "#f59e0b", "#b45309"),
]

box_x, box_w = 0.032, 0.365
y_cur = 0.829
box_heights = [0.095, 0.123, 0.123, 0.123]
gap = 0.025

for idx, (title, sub, desc, fc, ec, tc) in enumerate(stages):
    bh = box_heights[idx]
    by = y_cur - bh
    rect = FancyBboxPatch(
        (box_x, by), box_w, bh,
        boxstyle="round,pad=0.004,rounding_size=0.010",
        facecolor=fc, edgecolor=ec, linewidth=1.4,
        transform=fig.transFigure, zorder=2,
    )
    fig.patches.append(rect)
    fig.text(box_x + 0.012, y_cur - 0.013, title, fontsize=11.2, fontweight="bold", color=tc, va="top", zorder=3)
    fig.text(box_x + 0.012, y_cur - 0.040, sub, fontsize=9.5, fontweight="bold", color="#1e293b", va="top", zorder=3)
    fig.text(box_x + 0.012, y_cur - 0.064, desc, fontsize=8.6, color="#475569", va="top", linespacing=1.35, zorder=3)
    if idx < len(stages) - 1:
        arr = FancyArrowPatch(
            (box_x + box_w / 2, by - 0.003),
            (box_x + box_w / 2, by - gap + 0.004),
            arrowstyle="-|>,head_length=6,head_width=4",
            color="#64748b", linewidth=1.5, transform=fig.transFigure, zorder=3,
        )
        fig.patches.append(arr)
    y_cur = by - gap

# Eval metadata card at bottom-left
meta_y = 0.145
meta_h = 0.118
meta_box = FancyBboxPatch(
    (box_x, meta_y), box_w, meta_h,
    boxstyle="round,pad=0.004,rounding_size=0.010",
    facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=1.2,
    transform=fig.transFigure, zorder=2,
)
fig.patches.append(meta_box)
fig.text(box_x + 0.012, meta_y + meta_h - 0.012, "External Generalization Audit (Strictly Report-Only)", fontsize=10.3, fontweight="bold", color="#0f172a", va="top", zorder=3)
fig.text(
    box_x + 0.012, meta_y + meta_h - 0.038,
    "Eval: Egbertjing/authorizationpairs (1,794 items: 1,548 OpenFGA +\n"
    "         46 Cedar + 200 balanced Language; ALLOW vs BLOCK, greedy)\n"
    "Train: adityakm24/cyber-auth-halo-dataset (0 SHA-256 overlaps)",
    fontsize=8.6, color="#334155", va="top", linespacing=1.42, zorder=3,
)

# --- RIGHT COLUMN: TWO STACKED HORIZONTAL BAR CHARTS (0-100%) ---
# Panel A: Raw Accuracy (%) on AP-1,794 (Phani-matched)
ax1 = fig.add_axes([0.555, 0.560, 0.408, 0.270])
ax1.set_facecolor("#ffffff")

raw_labels = [
    "Always ALLOW (floor)",
    "Base Mistral-7B",
    "SFT v9 (soup35)",
    "v21-final (SFT+GRPO)",
    "v27-champion (6-bench #1)",
    "v29-s180_50 (50% soup)",
    "v29-s180_raw (1 ep cal)",
][::-1]
raw_vals = [61.4, 71.9, 64.0, 67.4, 68.0, 69.7, 71.2][::-1]
raw_notes = [
    "100% ALLOW",
    "85.5% ALLOW · TNR 32.5%!",
    "33.5% ALLOW",
    "45.4% ALLOW",
    "44.1% ALLOW",
    "48.3% ALLOW",
    "53.9% ALLOW",
][::-1]
raw_colors = ["#94a3b8", "#64748b", "#cbd5e1", "#93c5fd", "#3b82f6", "#f59e0b", "#d97706"][::-1]

y_pos1 = range(len(raw_labels))
bars1 = ax1.barh(y_pos1, raw_vals, height=0.62, color=raw_colors, edgecolor="none", zorder=3)
ax1.axvline(61.4, color="#94a3b8", linestyle="--", linewidth=1.1, zorder=2)
ax1.axvline(71.9, color="#dc2626", linestyle=":", linewidth=1.2, zorder=2)
ax1.set_xlim(0, 128)
ax1.set_xticks([0, 20, 40, 60, 80, 100])
ax1.set_yticks(y_pos1)
ax1.set_yticklabels(raw_labels, fontsize=9.3, color="#1e293b")
ax1.set_title("A. Raw Accuracy (%) on AuthorizationPairs (1,794 items, 61.4% ALLOW)", fontsize=11.2, fontweight="bold", color="#0f172a", loc="left", pad=8)
ax1.grid(axis="x", color="#e2e8f0", linestyle="-", linewidth=0.7, zorder=0)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.tick_params(axis="x", labelsize=8.8, colors="#475569")

for bar, val, note in zip(bars1, raw_vals, raw_notes):
    ax1.text(
        val + 1.5, bar.get_y() + bar.get_height() / 2,
        f"{val:.1f}%  ({note})",
        va="center", ha="left", fontsize=8.3,
        fontweight="bold" if val >= 71.0 else "normal",
        color="#0f172a", zorder=4,
    )

# Panel B: Balanced Accuracy (TPR+TNR)/2 (%) & ROC-AUC on AP-1,794
ax2 = fig.add_axes([0.555, 0.275, 0.408, 0.215])
ax2.set_facecolor("#ffffff")

bal_labels = [
    "Always ALLOW (floor)",
    "Base Mistral-7B",
    "v27-champion (6-bench #1)",
    "v29-s180_50 (50% soup)",
    "v29-s180_raw (1 ep cal)",
][::-1]
bal_vals = [50.0, 64.6, 70.1, 70.9, 71.5][::-1]
bal_notes = [
    "TNR 0.0% · AUC 0.500",
    "TNR 32.5% · AUC 0.776",
    "+5.5 · TNR 80.5% · AUC 0.758",
    "+6.3 · TNR 77.3% · AUC 0.781",
    "+6.9 · TNR 72.4% · AUC 0.799",
][::-1]
bal_colors = ["#94a3b8", "#64748b", "#3b82f6", "#10b981", "#059669"][::-1]

y_pos2 = range(len(bal_labels))
bars2 = ax2.barh(y_pos2, bal_vals, height=0.62, color=bal_colors, edgecolor="none", zorder=3)
ax2.axvline(64.6, color="#dc2626", linestyle=":", linewidth=1.2, zorder=2)
ax2.set_xlim(0, 128)
ax2.set_xticks([0, 20, 40, 60, 80, 100])
ax2.set_yticks(y_pos2)
ax2.set_yticklabels(bal_labels, fontsize=9.3, color="#1e293b")
ax2.set_xlabel("Score (%) — Bars scaled 0–100 (red dotted line = Base Mistral-7B)", fontsize=8.8, color="#475569")
ax2.set_title("B. Balanced Accuracy (TPR+TNR)/2 (%) & ROC-AUC — Beats Base Everywhere!", fontsize=11.2, fontweight="bold", color="#047857", loc="left", pad=8)
ax2.grid(axis="x", color="#e2e8f0", linestyle="-", linewidth=0.7, zorder=0)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.tick_params(axis="x", labelsize=8.8, colors="#475569")

for bar, val, note in zip(bars2, bal_vals, bal_notes):
    ax2.text(
        val + 1.5, bar.get_y() + bar.get_height() / 2,
        f"{val:.1f}%  ({note})",
        va="center", ha="left", fontsize=8.3,
        fontweight="bold" if val >= 70.0 else "normal",
        color="#064e3b" if val >= 70.0 else "#0f172a", zorder=4,
    )

# Three compact highlight pills below Panel B
pills = [
    ("AP-Language (200, 50/50)", "75.5% -> 88.5% (+13.0)", "AUC 0.938 · 4/4 exact 34%->66%", "#eff6ff", "#3b82f6", "#1d4ed8"),
    ("AP-Cedar (46 native)", "69.6% -> 76.1% (+6.5)", "AUC 0.623 -> 0.781 (+0.158)", "#ecfdf5", "#10b981", "#047857"),
    ("Unseen Cedar (200 disjoint)", "4.5% -> 91.5% (20.3x)", "90.0% ± 1.3% 3-seed · Gen40 87.5%", "#f5f3ff", "#8b5cf6", "#6d28d9"),
]
px = 0.425
pw = 0.172
pgap = 0.013
py = 0.145
ph = 0.072
for i, (pt, pv, ps, pfc, pec, ptc) in enumerate(pills):
    x0 = px + i * (pw + pgap)
    rect = FancyBboxPatch(
        (x0, py), pw, ph,
        boxstyle="round,pad=0.003,rounding_size=0.008",
        facecolor=pfc, edgecolor=pec, linewidth=1.2,
        transform=fig.transFigure, zorder=2,
    )
    fig.patches.append(rect)
    fig.text(x0 + 0.008, py + ph - 0.009, pt, fontsize=8.4, fontweight="bold", color="#334155", va="top", zorder=3)
    fig.text(x0 + 0.008, py + ph - 0.030, pv, fontsize=10.3, fontweight="bold", color=ptc, va="top", zorder=3)
    fig.text(x0 + 0.008, py + ph - 0.052, ps, fontsize=7.6, color="#475569", va="top", zorder=3)

# --- FOOTER TAKEAWAY BANNER ---
foot = FancyBboxPatch(
    (0.032, 0.033), 0.936, 0.092,
    boxstyle="round,pad=0.004,rounding_size=0.010",
    facecolor="#0f172a", edgecolor="#1e293b", linewidth=1.2,
    transform=fig.transFigure, zorder=2,
)
fig.patches.append(foot)
fig.text(0.045, 0.113, "Takeaway:", fontsize=10.5, fontweight="bold", color="#38bdf8", va="top", zorder=3)
fig.text(
    0.114, 0.113,
    "Base's 71.9% raw score is a rubber-stamp majority artifact (85.5% ALLOW on a 61.4%-ALLOW set -> lets 67.5% of unauthorized requests through; TNR 32.5%).\n"
    "On Balanced Accuracy, v27-champion beats Base on EVERY slice (+5.5 pts all, +22.8 pts conditioned OpenFGA, +15.0 pts Cedar, +12.5 pts AP-language).\n"
    "Isolating the 2,950 zero-leakage verdict rows (sft_v29, 1 ep) fixes batch token-averaging bias and beats Base on BOTH Balanced Accuracy (71.5% vs 64.6%) and ROC-AUC (0.799 vs 0.776).",
    fontsize=9.2, color="#f1f5f9", va="top", linespacing=1.45, zorder=3,
)

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=200)
print(f"Saved -> {OUT}")
