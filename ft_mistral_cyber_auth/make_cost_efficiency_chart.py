#!/usr/bin/env python3
"""Generate Halo Token & Inference Cost-Efficiency Pareto chart for Mistral-7B."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.4), dpi=180)
fig.patch.set_facecolor("#ffffff")

# ---------------------------------------------------------------------------
# Panel 1: Structured Cyber-Auth (417 tasks, 0 tool calls, 1 turn)
# Output tokens/task AND tokens per solved task (Base vs v27-champion)
# ---------------------------------------------------------------------------
ax1.set_facecolor("#f8fafc")
cats = [
    "Held-Out OpenFGA\n(n=156)",
    "cedar_probe\n(n=61)",
    "Unseen Cedar\n(n=200)",
    "Pooled Structured\n(n=417)",
]
base_tok = [10.80, 195.80, 165.58, 112.1]
v27_tok  = [10.26, 100.41,  88.81,  61.2]
base_acc = [51.3, 0.0, 4.5, 21.3]
v27_acc  = [84.6, 91.8, 91.5, 89.0]

x = np.arange(len(cats))
w = 0.35

bars_b = ax1.bar(x - w/2, base_tok, w, label="Base Mistral-7B-Instruct-v0.3", color="#94a3b8", edgecolor="#475569", linewidth=0.8)
bars_v = ax1.bar(x + w/2, v27_tok,  w, label="Mistral-7B v27-champion (locked)", color="#0284c7", edgecolor="#0369a1", linewidth=0.9)

for i, (bb, bv) in enumerate(zip(bars_b, bars_v)):
    dx_b = -0.05 if i == 0 else 0.0
    dx_v = 0.06 if i == 0 else 0.0
    ax1.text(bb.get_x() + bb.get_width()/2 + dx_b, bb.get_height() + 4,
             f"{base_tok[i]:.1f}t\n({base_acc[i]:.1f}%)",
             ha="center", va="bottom", fontsize=7.9, color="#334155")
    delta_pct = (v27_tok[i] / base_tok[i] - 1.0) * 100
    ax1.text(bv.get_x() + bv.get_width()/2 + dx_v, bv.get_height() + 4,
             f"{v27_tok[i]:.1f}t ({delta_pct:+.0f}%)\n({v27_acc[i]:.1f}%)",
             ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#0369a1")

ax1.set_xticks(x)
ax1.set_xticklabels(cats, fontsize=9.5, color="#0f172a")
ax1.set_ylabel("Mean Output Tokens / Task (lower = cheaper)", fontsize=10, fontweight="bold", color="#0f172a")
ax1.set_ylim(0, 295)
ax1.grid(axis="y", linestyle="--", alpha=0.45, color="#cbd5e1")
ax1.set_axisbelow(True)
ax1.set_title("A. Structured Cyber-Auth: Token Cut at Schema Floor\n(0 tool calls, 1 turn, 100% first-pass valid JSON, 0% truncation)",
              fontsize=10.8, fontweight="bold", color="#0f172a", pad=10)
ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.8)

# Callout box with Tokens per Solved Task
callout = (
    "Effective Cost = Tokens per Solved Task (mean_tok / strict_acc)\n"
    "• Pooled (417):   525.2  →  68.8 tok/solve   (-86.9%, 7.6× cheaper)\n"
    "• Unseen Cedar: 3,679.6  →  97.2 tok/solve   (-97.4%, 37.9× cheaper)\n"
    "• OpenFGA (156):   21.1  →  12.1 tok/solve   (-42.4%, near 10t JSON floor)"
)
ax1.text(0.02, 0.96, callout, transform=ax1.transAxes,
         ha="left", va="top", fontsize=8.1, color="#0f172a",
         bbox=dict(boxstyle="round,pad=0.45", facecolor="#ecfeff", edgecolor="#06b6d4", linewidth=1.0))

# ---------------------------------------------------------------------------
# Panel 2: External AuthorizationPairs (1,794): Balanced Accuracy vs Tokens
# ---------------------------------------------------------------------------
ax2.set_facecolor("#f8fafc")

pts = [
    # (name, tokens, bal_acc, raw_acc, color, marker, dx, dy, ha)
    ("Base Direct\n(1t | 71.9% raw)",       1.0,   64.60, 71.91, "#64748b", "o",  1.18, -2.0, "left"),
    ("v29-s180 Direct\n(1t | 71.2% raw)",   1.0,   71.46, 71.24, "#0284c7", "s",  1.18,  2.1, "left"),
    ("grpo-v31 GRPO\n(5t | 65.3% raw)",     5.0,   69.49, 65.27, "#0ea5e9", "D",  1.15, -2.4, "left"),
    ("v29-s180 CoT\n(28t | 72.0% raw #1)", 28.2,   71.88, 72.02, "#059669", "*",  1.15,  2.3, "left"),
    ("v27 CoT\n(92t | 64.6% raw)",         91.8,   67.66, 64.60, "#0284c7", "^",  0.82, -2.5, "right"),
    ("v32 Concise CoT\n(215t | 67.1% raw)",215.3,  69.09, 67.11, "#7c3aed", "P",  0.85,  1.2, "right"),
    ("v30a Self-RFT\n(360t | 65.0% raw)", 359.8,   66.08, 64.99, "#f59e0b", "v",  0.84, -2.4, "right"),
    ("Base CoT\n(398t | 61.1% raw)",      397.6,   60.60, 61.09, "#94a3b8", "o",  0.84, -2.4, "right"),
    ("v32 Concise maj@5\n(5×215t | 72.9% #1)", 1073.0, 72.88, 69.90, "#dc2626", "*", 0.85, 2.0, "right"),
    ("v30b Verbose CoT\n(1,300t | trunc)",1300.2,  49.45, 47.05, "#ef4444", "X",  0.85,  1.2, "right"),
]

# Pareto frontier line (non-dominated in min tokens, max Balanced Acc)
pareto_x = [1.0, 28.2, 1073.0]
pareto_y = [71.46, 71.88, 72.88]
ax2.plot(pareto_x, pareto_y, linestyle="--", color="#059669", linewidth=1.8, alpha=0.85, zorder=2,
         label="Mistral-7B Cost-Efficiency Pareto Frontier")

for name, tok, bal, raw, col, mk, mult_x, dy, ha in pts:
    sz = 190 if mk == "*" else 85
    ax2.scatter([tok], [bal], s=sz, c=col, marker=mk, edgecolors="#0f172a", linewidths=0.8, zorder=4)
    ax2.annotate(
        name,
        xy=(tok, bal),
        xytext=(tok * mult_x, bal + dy),
        fontsize=8.0,
        fontweight="bold" if mk == "*" or "v29-s180 Direct" in name else "normal",
        color="#0f172a",
        ha=ha,
        va="center",
        arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.7, shrinkA=0, shrinkB=4),
    )

ax2.set_xscale("log")
ax2.set_xlim(0.7, 2500)
ax2.set_ylim(46, 77)
ax2.set_xlabel("Total Output Tokens / Task (log scale; lower = faster & cheaper)", fontsize=10, fontweight="bold", color="#0f172a")
ax2.set_ylabel("Balanced Accuracy on AP-1,794 (%)", fontsize=10, fontweight="bold", color="#0f172a")
ax2.grid(True, which="both", linestyle="--", alpha=0.4, color="#cbd5e1")
ax2.set_axisbelow(True)
ax2.set_title("B. External AuthorizationPairs (1,794): Accuracy vs Token Spend\n(v29 CoT cuts Base CoT tokens 14.1× while lifting Bal Acc +11.3 pts)",
              fontsize=10.8, fontweight="bold", color="#0f172a", pad=10)
ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.8)

fig.suptitle("Mistral-7B Cyber-Auth — Halo Cost & Token-Efficiency Analysis (0 Tool Calls, Single-Turn)",
             fontsize=13, fontweight="bold", color="#0f172a", y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.95])
out = "people/narayanasastry-rvds/mistral7b/results/mistral7b_token_cost_efficiency.png"
plt.savefig(out, dpi=180)
print("Saved", out)
