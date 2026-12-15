"""Variant of a CMA source vector: dev/make_variant.py SRC.json OUT.json 'idx=val,idx=*fac,...'
x layout (stages.Full): key k (0..3) at 10k: hip_pitch, hip_roll, knee, ankle_pitch, waist_pitch, shoulder_pitch,
shoulder_roll, elbow, wrist_pitch, duration; x[40] final duration to PATH0; x[41] arm kp mult, x[42] wrist kp mult."""
import json, sys
b = json.load(open(sys.argv[1])); x = list(b["x"])
for item in [s for s in sys.argv[3].split(",") if s]:
    i, v = item.split("=")
    x[int(i)] = x[int(i)] * float(v[1:]) if v.startswith("*") else float(v)
b["x"] = x
json.dump(b, open(sys.argv[2], "w"))
