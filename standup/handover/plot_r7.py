"""Full-chain traces for handover_sim results: pelvis z and tilt vs time from get-up start, with the gate opening (dashed)
and the deploy's first command (dotted) per trial. Usage: plot_r7.py OUT.png RESULT.json ..."""
import json, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
files = sys.argv[2:]
fig, ax = plt.subplots(2, len(files), figsize=(7 * len(files), 6), sharex=True, squeeze=False)
for j, f in enumerate(files):
    r = json.load(open(f))
    for tr in r["trials"]:
        L = [x for x in tr["log"] if x["ph"] != "idle"]
        if not L: continue
        t0 = L[0]["t"]; tt = [x["t"] - t0 for x in L]
        ln, = ax[0][j].plot(tt, [x["z"] for x in L], lw=1.1, label=f"k{tr['k']} {tr['result'][:30]}")
        ax[1][j].plot(tt, [x["tilt"] for x in L], lw=1.1, color=ln.get_color())
        ev = tr["events"]; base = ev.get("deploy_loaded", 0)
        for key, ls in (("gate_open", "--"), ("first_deploy_cmd", ":")):
            if key in ev:
                for a in ax[:, j]: a.axvline(ev[key] - base, color=ln.get_color(), ls=ls, lw=0.8)
    ax[0][j].set_title(f.split("/")[-1] + "  (-- gate open, : first SONIC cmd)", fontsize=9)
    ax[0][j].set_ylabel("pelvis z (m)"); ax[1][j].set_ylabel("tilt (deg)"); ax[1][j].set_xlabel("s after get-up start")
    ax[0][j].axhline(0.6, color="0.8", lw=0.6); ax[1][j].axhline(20, color="0.8", lw=0.6); ax[0][j].legend(fontsize=7)
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=85); print(sys.argv[1])
