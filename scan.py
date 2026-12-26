"""Scan the patch antenna and print the power that is missing from the S-parameters. Nothing in the model absorbs, so it should be zero.

    python scan.py --palace <path of palace> [--port lumped] [--phi 90] [--np 4] [--angles 0 30 50 60] [--full-turn]

--phi 0 is the E-plane, 90 the H-plane. --full-turn adds 2 pi / D to the wave vector: the same array, so the same S are expected."""
import argparse
import csv
import json
import math
import subprocess
from pathlib import Path

D, F = 14.99, 10.0                  # cell in mm, frequency in GHz
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--palace", default="palace")
p.add_argument("--np", type=int, default=4)
p.add_argument("--port", choices=("wave", "lumped"), default="wave")
p.add_argument("--phi", type=float, default=0.0)
p.add_argument("--angles", type=float, nargs="+", default=[0, 10, 20, 30, 40, 50, 60])
p.add_argument("--full-turn", action="store_true")
a = p.parse_args()


def table(file):
    """|S| in dB of the only frequency."""
    with open(file) as f:
        head, *rows = list(csv.reader(f))
    return {h.strip().split("|")[1]: float(v) for h, v in zip(head, rows[0]) if "(dB)" in h}


for theta in a.angles:
    k = 2 * math.pi * F * 1e9 / 299792458e3 * math.sin(math.radians(max(theta, 1e-3)))      # 1/mm; at exactly 0, TE and TM are not defined
    port = ({"LumpedPort": [{"Index": 1, "Attributes": [11], "R": 50.0, "Direction": "+R", "Excitation": 1}]} if a.port == "lumped" else
            {"WavePort": [{"Index": 1, "Attributes": [11], "Excitation": 1}]})
    linear = {"Type": "Default", "KSPType": "GMRES", "Tol": 1e-7, "MaxIts": 400, "ComplexCoarseSolve": True}
    if a.full_turn:
        linear["MGMaxLevels"] = 1                                                           # a direct solve
    elif theta > 50:
        linear["PCMatShifted"] = True                                                       # does not converge without it, see issue 1404
    config = {
        "Problem": {"Type": "Driven", "Verbose": 2, "Output": "postpro"},
        "Model": {"Mesh": "patch.msh", "L0": 1e-3},
        "Domains": {"Materials": [{"Attributes": [1]}, {"Attributes": [2], "Permittivity": 3.6}, {"Attributes": [3], "Permittivity": 2.1}]},
        "Boundaries": {
            "PEC": {"Attributes": [13]},
            "Periodic": {
                "FloquetWaveVector": [k * math.cos(math.radians(a.phi)) + a.full_turn * 2 * math.pi / D, k * math.sin(math.radians(a.phi)), 0.0],
                "FloquetReferenceFrequency": F,
                "BoundaryPairs": [{"DonorAttributes": [21], "ReceiverAttributes": [22], "Translation": [D, 0.0, 0.0]},
                                  {"DonorAttributes": [23], "ReceiverAttributes": [24], "Translation": [0.0, D, 0.0]}]},
            **port,
            "FloquetPort": [{"Index": 2, "Attributes": [12], "MaxOrder": 1}]},
        "Solver": {"Order": 2, "Driven": {"Samples": [{"Type": "Point", "Freq": [F]}]}, "Linear": linear}}
    Path("patch.json").write_text(json.dumps(config, indent=2))
    with open("palace.log", "w") as log:
        subprocess.run([a.palace, "-np", str(a.np), "patch.json"], stdout=log, stderr=subprocess.STDOUT, check=True)
    if "did not converge" in Path("palace.log").read_text():
        print("not converged:", end=" ")
    S = table("postpro/port-S.csv") | table("postpro/port-floquet-S.csv")
    power = sum(10 ** (v / 10) for v in S.values() if not math.isnan(v))
    print(f"{a.port} port, theta {theta:g}, phi {a.phi:g}: missing {100 * (1 - power):.3f} %, |S11| {10 ** (S['S[1][1]'] / 20):.4f}", flush=True)
