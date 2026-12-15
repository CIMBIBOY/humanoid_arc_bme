"""Pelvis height and tilt vs time (t = 0 at the deploy's first rt/lowcmd) for free_start_sim / handover_sim result files.
    plot_runs.py OUT.png RESULT.json [RESULT.json ...]"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

out, files = sys.argv[1], sys.argv[2:]
fig, ax = plt.subplots(2, len(files), figsize=(4.2 * len(files), 6), sharex=True, squeeze=False)
for j, f in enumerate(files):
    r = json.load(open(f))
    name = f.rsplit("/", 1)[-1].replace(".json", "")
    for tr in r["trials"]:
        ev = tr["events"]
        t0 = ev.get("first_cmd", ev.get("first_deploy_cmd"))
        if t0 is None:
            continue
        L = [e for e in tr["log"] if e["t"] >= t0 - 1.0]
        t = [e["t"] - t0 for e in L]
        ax[0][j].plot(t, [e["z"] for e in L], lw=1)
        ax[1][j].plot(t, [e["tilt"] for e in L], lw=1)
        for key, c in (("init_done", "g"), ("start", "r"), ("start_sent", "r")):
            if key in ev:
                ax[0][j].axvline(ev[key] - t0, color=c, lw=0.5, ls="--")
    ax[0][j].set_title(name, fontsize=9)
    ax[0][j].set_ylabel("pelvis z (m)")
    ax[1][j].set_ylabel("tilt (deg)")
    ax[1][j].set_xlabel("s after the deploy's first command")
    ax[0][j].set_ylim(0, 0.9)
    ax[1][j].set_ylim(0, 110)
    ax[1][j].set_xlim(-1, 14)
fig.suptitle("green = Init Done, red = start message", fontsize=9)
fig.tight_layout()
fig.savefig(out, dpi=90)
print(out)
