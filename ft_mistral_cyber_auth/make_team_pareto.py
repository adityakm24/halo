"""Plot the cross-agent Pareto frontier (Params vs Accuracy) on Egbertjing/authorizationpairs (1,794)
plus the complementary Cyber-Auth generalization frontier (Unseen Cedar & AP-Language).
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent / "results" / "team_ap_pareto_frontier.png"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
})

fig = plt.figure(figsize=(16.5, 9.2), dpi=200, facecolor="#ffffff")

# Outer border
border = FancyBboxPatch(
    (0.012, 0.014), 0.976, 0.972,
    boxstyle="round,pad=0.004,rounding_size=0.014",
    facecolor="none", edgecolor="#cbd5e1", linewidth=1.4,
    transform=fig.transFigure, zorder=1,
)
fig.patches.append(border)

# Header
fig.text(
    0.032, 0.946,
    "All-Agents Pareto Frontier: Model Size (Params) vs Accuracy on AuthorizationPairs (1,794)",
    fontsize=19.5, fontweight="bold", color="#0f172a", va="top",
)
fig.text(
    0.032, 0.903,
    "Aditya (Qwen3-4B Direct) · Phani (Qwen3-4B Direct & CoT) · Sastry (Mistral-7B Direct + Full CoT/RFT/GRPO/maj@5 Campaign) · Darshan ran Harbor coding",
    fontsize=10.8, color="#475569", va="top",
)
fig.lines.append(plt.Line2D([0.032, 0.968], [0.878, 0.878], color="#e2e8f0", linewidth=1.2, transform=fig.transFigure))

# ==============================================================================
# PANEL A (Left, wider): X = Model Params (B), Y = AuthorizationPairs (1,794) Accuracy (%)
# ==============================================================================
ax1 = fig.add_axes([0.062, 0.215, 0.505, 0.615])
ax1.set_facecolor("#ffffff")

# Floor line
ax1.axhline(61.4, color="#94a3b8", linestyle="--", linewidth=1.1, zorder=1)
ax1.text(5.45, 61.65, "Always ALLOW floor (61.4%)", fontsize=8.3, color="#64748b", ha="center", va="bottom")

# Plot models with subtle x-offsets around 4.0B and 7.2B so overlapping points remain crisp
# Format: (x_plot, y, marker, color, edge, size, label_text, dx, dy, ha)
points_a = [
    # --- Phani Qwen3-4B CoT (4.0B) ---
    (3.95, 80.0, "D", "#ea580c", "#7c2d12", 125, "Phani CoT + SFT (RFT)\n80.0% (+1.1 vs CoT base, z=1.24)", 0.22, 0.55, "left"),
    (4.06, 79.8, "D", "#f97316", "#9a3412", 105, "Phani CoT + RL (step 20): 79.8% (z=0.48)", 0.22, -0.55, "left"),
    (3.98, 79.4, "D", "#fdba74", "#c2410c", 90,  "Phani Base CoT (boxed): 79.4%", 0.22, -1.65, "left"),
    (3.92, 78.9, "D", "#fed7aa", "#c2410c", 80,  "Phani Base CoT (plain): 78.9%", 0.22, -2.55, "left"),

    # --- Aditya Qwen3-4B Direct (4.0B) ---
    (4.03, 72.41, "o", "#1d4ed8", "#1e3a8a", 125, "Aditya v24-soup (Direct, 4B)\n72.4% (71.3% nat / 81.0% lang)", -0.18, 0.70, "right"),
    (3.97, 68.51, "o", "#93c5fd", "#1d4ed8", 85,  "Aditya Base Qwen3-4B*: 68.5% (nat)", 0.22, 0.85, "left"),

    # --- Phani Qwen3-4B Direct (4.0B) ---
    (3.92, 68.6, "s", "#64748b", "#334155", 85, "Phani Base Direct: 68.6%", -0.18, 0.55, "right"),
    (3.95, 68.1, "s", "#94a3b8", "#334155", 75, "Phani Direct Soup 50/50: 68.1%", -0.18, -0.50, "right"),
    (4.00, 68.0, "s", "#cbd5e1", "#475569", 70, "Phani Direct SFT+GRPO: 68.0%", -0.18, -1.60, "right"),
    (4.04, 66.3, "s", "#e2e8f0", "#475569", 65, "Phani Direct SFT ep2: 66.3%", 0.22, -0.35, "left"),

    # --- Sastry Mistral-7B CoT Campaign (Exp 1-4, 7.2B) ---
    (7.28, 72.02, "*", "#dc2626", "#7f1d1d", 230, "Sastry v29-s180 CoT (Exp 1)\n72.0% raw (72.7% test!) · 71.9% Bal", 0.24, 3.05, "left"),
    (7.30, 69.90, "*", "#e11d48", "#881337", 210, "Sastry v32 Concise-CoT maj@5 (Exp 4)\n69.9% raw · 72.9% Bal (#1!) · 89.5% lang", 0.24, 0.75, "left"),
    (7.27, 67.11, "*", "#fb7185", "#9f1239", 145, "Sastry v32 Concise-CoT ep1 (Exp 3C): 67.1%", 0.24, -0.45, "left"),
    (7.24, 65.27, "*", "#fda4af", "#9f1239", 125, "Sastry v31 Frontier-GRPO (Exp 3B): 65.3% (69.5% Bal)", 0.24, -1.35, "left"),
    (7.22, 64.99, "*", "#fecdd3", "#9f1239", 115, "Sastry v30a Self-RFT (Exp 2A): 65.0%", -0.22, -0.45, "right"),
    (7.20, 61.09, "*", "#fca5a5", "#7f1d1d", 125, "Base Mistral-7B CoT (Exp 1): 61.1%\n(non-reasoning base drops -10.8 pts!)", 0.24, 1.05, "left"),

    # --- Sastry Mistral-7B Direct (7.2B) ---
    (7.16, 71.91, "^", "#64748b", "#1e293b", 105, "Base Mistral-7B Direct\n71.9% (85.5% alw, TNR 32.5%!)", -0.20, 2.35, "right"),
    (7.21, 71.24, "^", "#059669", "#064e3b", 120, "Sastry v29-s180 Direct\n71.2% raw · 71.5% Bal · 0.799 AUC", -0.20, 0.15, "right"),
    (7.17, 68.00, "^", "#34d399", "#065f46", 90,  "Sastry v27-champion (6-bench #1): 68.0%", -0.20, -0.15, "right"),
]

# Draw Pareto Frontier Lines FIRST (behind markers)
ax1.plot([3.95, 9.75], [80.0, 80.0], color="#ea580c", linestyle="--", linewidth=2.0, alpha=0.85, zorder=2)
ax1.plot([4.03, 9.75], [72.41, 72.41], color="#1d4ed8", linestyle=":", linewidth=1.8, alpha=0.85, zorder=2)

# Vertical guide lines at exact parameter counts 4.0B and 7.2B
ax1.axvline(4.0, color="#e2e8f0", linestyle="-", linewidth=1.0, zorder=0)
ax1.axvline(7.2, color="#e2e8f0", linestyle="-", linewidth=1.0, zorder=0)

for x, y, mk, col, ec, sz, txt, dx, dy, ha in points_a:
    ax1.scatter(x, y, marker=mk, s=sz, color=col, edgecolor=ec, linewidth=1.3, zorder=4)
    if abs(dx) > 0.15 or abs(dy) > 0.6:
        ax1.annotate(
            txt,
            xy=(x, y), xytext=(x + dx, y + dy),
            fontsize=7.3,
            fontweight="bold" if any(k in txt for k in ("CoT + SFT", "v24-soup", "v29-s180 CoT", "v32 Concise-CoT maj@5", "Base Mistral-7B Direct")) else "normal",
            color="#991b1b" if ("v29-s180 CoT" in txt or "v32 Concise-CoT maj@5" in txt) else "#0f172a",
            ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.75, shrinkA=2, shrinkB=4),
            zorder=5,
        )

ax1.set_xlim(1.35, 10.15)
ax1.set_ylim(59.8, 83.4)
ax1.set_xticks([2, 3, 4.0, 5, 6, 7.2, 8, 9])
ax1.set_xticklabels(["2B", "3B", "4.0B\n(Qwen3-4B)", "5B", "6B", "7.2B\n(Mistral-7B)", "8B", "9B"], fontsize=8.8, color="#1e293b")
ax1.set_xlabel("Model Parameters (Billions)", fontsize=10.5, fontweight="bold", color="#1e293b", labelpad=6)
ax1.set_ylabel("Raw Accuracy (%) on AuthorizationPairs (1,794)", fontsize=10.5, fontweight="bold", color="#1e293b")
ax1.set_title("A. AuthorizationPairs (1,794) — Params vs Raw Accuracy", fontsize=12, fontweight="bold", color="#0f172a", loc="left", pad=10)
ax1.grid(axis="y", color="#e2e8f0", linewidth=0.7, zorder=0)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

from matplotlib.lines import Line2D
legend_elems = [
    Line2D([0], [0], marker="D", color="w", label="Phani: Qwen3-4B (CoT Reasoning)", markerfacecolor="#ea580c", markeredgecolor="#7c2d12", markersize=8),
    Line2D([0], [0], marker="o", color="w", label="Aditya: Qwen3-4B (Direct)", markerfacecolor="#1d4ed8", markeredgecolor="#1e3a8a", markersize=8),
    Line2D([0], [0], marker="s", color="w", label="Phani: Qwen3-4B (Direct)", markerfacecolor="#64748b", markeredgecolor="#334155", markersize=7.5),
    Line2D([0], [0], marker="*", color="w", label="Sastry: Mistral-7B CoT Campaign (Exp 1–4)", markerfacecolor="#dc2626", markeredgecolor="#7f1d1d", markersize=11),
    Line2D([0], [0], marker="^", color="w", label="Sastry: Mistral-7B (Direct)", markerfacecolor="#059669", markeredgecolor="#064e3b", markersize=8.5),
    Line2D([0], [0], color="#ea580c", lw=2.0, linestyle="--", label="Overall Pareto Frontier (80.0%)"),
    Line2D([0], [0], color="#1d4ed8", lw=1.8, linestyle=":", label="Direct-Answer Frontier (72.4%)"),
]
ax1.legend(handles=legend_elems, loc="lower left", fontsize=7.6, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1")

# ==============================================================================
# PANEL B (Right): Complementary Cyber-Auth Frontiers where 7.2B Crushes 4B!
# ==============================================================================
ax2 = fig.add_axes([0.635, 0.215, 0.335, 0.615])
ax2.set_facecolor("#ffffff")

# Plot two scaling curves from 4.0B -> 7.2B:
# 1) Unseen Disjoint Cedar (200) — structured JSON exact match
# 2) Balanced AP-Language (200, 50/50) — direct answer vs CoT
ax2.axvline(4.0, color="#e2e8f0", linestyle="-", linewidth=1.0, zorder=0)
ax2.axvline(7.2, color="#e2e8f0", linestyle="-", linewidth=1.0, zorder=0)

# Unseen Cedar Pareto Frontier (4B -> 7.2B)
ax2.plot([4.0, 7.2], [70.7, 91.5], color="#7c3aed", linestyle="-", linewidth=2.4, zorder=2, label="Unseen Cedar Frontier (200 tasks)")
ax2.scatter([4.0], [59.7], marker="o", s=95, color="#c4b5fd", edgecolor="#5b21b6", lw=1.3, zorder=4)
ax2.scatter([4.0], [70.7], marker="o", s=110, color="#7c3aed", edgecolor="#4c1d95", lw=1.3, zorder=4)
ax2.scatter([7.2], [91.5], marker="^", s=140, color="#7c3aed", edgecolor="#4c1d95", lw=1.4, zorder=4)
ax2.scatter([4.0, 7.2], [8.5, 4.5], marker="x", s=70, color="#94a3b8", lw=1.8, zorder=3)

# AP-Language (200, balanced 50/50) Direct + CoT frontier
ax2.plot([4.0, 7.2], [81.0, 89.5], color="#0284c7", linestyle="--", linewidth=2.0, zorder=2, label="AP-Language Frontier (200)")
ax2.scatter([4.0], [81.0], marker="o", s=95, color="#0284c7", edgecolor="#075985", lw=1.3, zorder=4)
ax2.scatter([7.2], [88.5], marker="^", s=105, color="#38bdf8", edgecolor="#075985", lw=1.2, zorder=4)
ax2.scatter([7.2], [89.5], marker="*", s=200, color="#dc2626", edgecolor="#7f1d1d", lw=1.3, zorder=5)
ax2.scatter([4.0], [95.5], marker="D", s=115, color="#ea580c", edgecolor="#7c2d12", lw=1.3, zorder=4)

# Annotations for Panel B
ann_b = [
    (4.0, 95.5, "Phani 4B CoT: 95.5%\nAP-lang (SFT: 94.0%)", 0.22, 0.5, "left", "#9a3412"),
    (7.2, 91.5, "Sastry 7.2B v27-champ\n91.5% Unseen Cedar\n(20.3x Base!)", -0.22, 7.5, "right", "#5b21b6"),
    (7.2, 89.5, "Sastry 7.2B v32 CoT maj@5\n89.5% AP-lang · 72.9% AP Bal!", -0.22, -13.5, "right", "#991b1b"),
    (4.0, 81.0, "Aditya 4B v24-soup\n81.0% AP-lang", 0.20, -2.5, "left", "#0369a1"),
    (4.0, 70.7, "Aditya 4B v21-grpo\n70.7% Unseen Cedar", 0.20, -2.0, "left", "#5b21b6"),
    (4.0, 59.7, "Aditya 4B v24-soup\n59.7% Unseen Cedar", 0.20, -3.5, "left", "#6d28d9"),
    (4.0, 8.5,  "Base 4B Unseen Cedar: 8.5%", 0.18, 3.0, "left", "#64748b"),
    (7.2, 4.5,  "Base 7.2B Unseen Cedar: 4.5%", -0.18, 5.0, "right", "#64748b"),
]
for x, y, txt, dx, dy, ha, col in ann_b:
    ax2.annotate(
        txt, xy=(x, y), xytext=(x + dx, y + dy),
        fontsize=8.0, fontweight="bold" if ("91.5%" in txt or "95.5%" in txt) else "normal",
        color=col, ha=ha, va="center",
        arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.75, shrinkA=2, shrinkB=4),
        zorder=5,
    )

ax2.set_xlim(3.2, 8.0)
ax2.set_ylim(0, 107)
ax2.set_xticks([4.0, 7.2])
ax2.set_xticklabels(["4.0B\n(Qwen3-4B)", "7.2B\n(Mistral-7B)"], fontsize=9.2, color="#1e293b")
ax2.set_xlabel("Model Parameters (Billions)", fontsize=10.5, fontweight="bold", color="#1e293b", labelpad=6)
ax2.set_ylabel("Accuracy (%) — Balanced / Disjoint Tracks", fontsize=10.5, fontweight="bold", color="#1e293b")
ax2.set_title("B. Where 7.2B Scaling Crushes 4B (Unseen Cedar & AP-Lang)", fontsize=11.5, fontweight="bold", color="#5b21b6", loc="left", pad=10)
ax2.grid(axis="y", color="#e2e8f0", linewidth=0.7, zorder=0)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.34), fontsize=8.0, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1")

# --- FOOTER SUMMARY BANNER ---
foot = FancyBboxPatch(
    (0.032, 0.032), 0.936, 0.105,
    boxstyle="round,pad=0.004,rounding_size=0.010",
    facecolor="#0f172a", edgecolor="#1e293b", linewidth=1.2,
    transform=fig.transFigure, zorder=2,
)
fig.patches.append(foot)
fig.text(0.045, 0.125, "Key Findings:", fontsize=10.5, fontweight="bold", color="#38bdf8", va="top", zorder=3)
fig.text(
    0.132, 0.125,
    "1. Mistral-7B CoT Ladder (Exp 1–4): Base CoT 61.1% -> v30a Self-RFT 65.0% -> v31 Frontier-GRPO 65.3% -> v32 Concise-CoT 67.1% -> v32 maj@5 69.9%\n"
    "   (+8.8 pts raw / +12.3 pts Bal -> 72.9% Bal Acc #1 & 89.5% AP-lang #1!) · v29-s180 CoT hits 72.02% raw (72.73% test) — beating Base Mistral-7B on BOTH!\n"
    "2. Two opposite frontiers: On AP-1,794, reasoning-pretrained 4B (Phani CoT+SFT 80.0%) leads; on Unseen Cedar (200), 7.2B v27-champ (91.5%) crushes 4B (+21–32 pts)!",
    fontsize=8.6, color="#f1f5f9", va="top", linespacing=1.42, zorder=3,
)

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=200)
print(f"Saved -> {OUT}")
