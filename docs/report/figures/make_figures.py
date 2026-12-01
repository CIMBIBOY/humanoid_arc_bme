"""Make the report plots. All numbers are copied from docs/click_to_go_experiments.md,
results.md and docs/project_notes/notes_sim.md (ids are in the figure captions in the report).
Run: python3 make_figures.py   (needs matplotlib)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, GREY, RED = "#2a6fb0", "#9aa3ad", "#c0392b"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e3e6ea", "grid.linewidth": 0.6,
                     "axes.axisbelow": True})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, name + ".pdf"))
    fig.savefig(os.path.join(HERE, name + ".png"), dpi=110)
    plt.close(fig)


# 1. plain route c1: strict successes per batch (click_to_go_experiments.md)
b = [("p10", 3, 6), ("p12", 0, 5), ("p13", 2, 6), ("p14", 3, 6), ("p17-19", 3, 18), ("p20", 3, 6),
     ("p28", 1, 6), ("p32", 1, 6), ("p35", 3, 6), ("p59+61", 1, 20), ("p60+62", 0, 20),
     ("p63", 3, 10), ("p66", 0, 10), ("p67", 2, 10), ("p68", 1, 10), ("p79", 1, 10),
     ("p80", 0, 10), ("p81", 0, 10), ("p84", 2, 10), ("p85", 2, 10)]
fig, ax = plt.subplots(figsize=(7.2, 3.1))
for i, (n, k, t) in enumerate(b):
    ax.bar(i, 100.0 * k / t, color=BLUE, width=0.7)
    ax.text(i, 100.0 * k / t + 2, "%d/%d" % (k, t), ha="center", fontsize=7)
ax.set_xticks(range(len(b)))
ax.set_xticklabels([x[0] for x in b], rotation=60, ha="right", fontsize=7)
ax.set_ylabel("strict successes (%)")
ax.set_ylim(0, 75)
save(fig, "fig_c1_batches")

# 2. LowState age and fall counts
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
names = ["p63", "p84", "p85", "gR3", "gS1", "gL1"]
vals = [80, 62, 64, 7, 18, 4]
cols = [RED] * 3 + [GREY] * 3
a1.bar(names, vals, color=cols, width=0.65)
for i, v in enumerate(vals):
    a1.text(i, v + 1.5, str(v), ha="center", fontsize=8)
a1.set_ylabel("median LowState age (ms)")
a1.set_title("full simulator (red) vs plain replay (grey)", fontsize=8)
a2.bar(["plain replay\n(gR1-3, gL1)", "full role\n(gL2)"], [0, 100.0 * 3 / 9],
       color=[GREY, RED], width=0.55)
a2.text(0, 1.5, "0 of 64", ha="center", fontsize=8)
a2.text(1, 33.3 + 1.5, "3 of 9", ha="center", fontsize=8)
a2.set_ylabel("replays that fell (%)")
a2.set_ylim(0, 50)
save(fig, "fig_stall")

# 3. SONIC gait tests
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
cmd = [0.20, 0.25, 0.30, 0.35, 0.40]
k1 = [0.12, 0.16, 0.23, 0.29, 0.35]
k2lo = [0.11, 0.13, 0.21, 0.27, 0.33]
k2hi = [0.12, 0.15, 0.22, 0.27, 0.34]
a1.plot([0.15, 0.45], [0.15, 0.45], color=GREY, lw=1, ls="--")
a1.text(0.36, 0.43, "ideal", color="#555", fontsize=8)
a1.plot(cmd, k1, "o-", color=BLUE, lw=1.8, ms=5)
a1.plot(cmd, [(x + y) / 2 for x, y in zip(k2lo, k2hi)], "s-", color=RED, lw=1.5, ms=4)
a1.text(0.405, 0.36, "gK1", color=BLUE, fontsize=8)
a1.text(0.405, 0.30, "gK2", color=RED, fontsize=8)
a1.set_xlabel("commanded speed (m/s)")
a1.set_ylabel("speed late in a 12 s walk (m/s)")
ideal = [2.0, 1.0, 0.6, 0.83, 0.5, 1.0]
fit = [1.96, 1.13, 0.61, 0.79, 0.50, 0.98]
a2.plot([0.4, 2.2], [0.4, 2.2], color=GREY, lw=1, ls="--")
a2.plot(ideal, fit, "o", color=BLUE, ms=6)
a2.set_xlabel("ideal circle radius (m)")
a2.set_ylabel("fitted radius (m)")
save(fig, "fig_gait")

# 4. scripted door sweeps (notes_sim.md: sw3 pull + sw2 s16-22, sw2 push; N=22 each)
fig, ax = plt.subplots(figsize=(4.6, 2.8))
x = [0, 1]
ax.bar([i - 0.19 for i in x], [16, 13], 0.36, color=BLUE, label="door open >= 30 deg, handle held")
ax.bar([i + 0.19 for i in x], [2, 9], 0.36, color=GREY, label="door open >= 80 deg, handle held")
for i, (a, c) in enumerate([(16, 2), (13, 9)]):
    ax.text(i - 0.19, a + 0.4, "%d" % a, ha="center", fontsize=8)
    ax.text(i + 0.19, c + 0.4, "%d" % c, ha="center", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(["pull (N=22)", "push (N=22)"])
ax.set_ylabel("strict successes")
ax.set_ylim(0, 24)
ax.legend(fontsize=7, frameon=False, loc="upper right")
save(fig, "fig_door_sweep")

# 5. PPO throughput (results.md)
fig, ax = plt.subplots(figsize=(4.6, 2.8))
n = [1024, 2048, 4096, 8192, 16384]
t = [34369, 63651, 103519, 178685, 245440]
ax.plot(n, [v / 1000.0 for v in t], "o-", color=BLUE, lw=1.8)
ax.set_xscale("log", base=2)
ax.set_xticks(n)
ax.set_xticklabels([str(v) for v in n], fontsize=7)
ax.set_xlabel("parallel environments")
ax.set_ylabel("thousand env-steps/s")
save(fig, "fig_throughput")
