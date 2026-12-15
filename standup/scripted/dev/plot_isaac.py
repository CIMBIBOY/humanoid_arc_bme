"""Whole-trial pelvis height and tilt from a handover_sim.py result file (get-up + hand-over).
    plot_isaac.py OUT.png RESULT.json"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

out, f = sys.argv[1], sys.argv[2]
r = json.load(open(f))
fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
for k, tr in enumerate(r["trials"]):
    L = tr["log"]
    t = [e["t"] for e in L]
    lab = f"k{k}: {tr.get('result', '?')}"
    ax[0].plot(t, [e["z"] for e in L], lw=1, label=lab)
    ax[1].plot(t, [e["tilt"] for e in L], lw=1)
    ev = tr.get("events", {})
    for key, c in (("getup_end", "k"), ("gate_open", "g"), ("first_deploy_cmd", "r")):
        if key in ev:
            ax[0].axvline(ev[key], color=c, lw=0.5, ls="--")
ax[0].axhline(0.73, color="gray", lw=0.5)
ax[0].set_ylabel("pelvis z (m)")
ax[1].set_ylabel("tilt (deg)")
ax[1].set_xlabel("t (s) from trial start; dashed: getup_end k, gate_open g, SONIC first cmd r")
ax[0].legend(fontsize=7, loc="upper left")
ax[0].set_title(f.rsplit("/", 1)[-1])
fig.tight_layout()
fig.savefig(out, dpi=90)
print(out)
