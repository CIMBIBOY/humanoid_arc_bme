"""Make a variant best.json from a 'full' best.json: scale push durations, arm gain."""
import json, sys
import numpy as np
b = json.load(open(sys.argv[1])); x = np.array(b["x"]); s = float(sys.argv[3])
nb = len(x) - 2
for i in list(range(9, nb, 10)) + [nb - 1]:
    x[i] *= s
if len(sys.argv) > 4: x[-2] = float(sys.argv[4])
b["x"] = x.tolist(); json.dump(b, open(sys.argv[2], "w"))
