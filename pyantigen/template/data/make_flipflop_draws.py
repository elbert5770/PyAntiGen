"""Write Flipflop_draws.json, the members file of the example prediction ``flipflop_draws`` (Modules/Prediction_registry.py).

The draws are made up: 40 independent lognormal draws (5 % standard deviation) around the values that generated Flipflop.csv. They are not a posterior and come from no fit. The seed is fixed, so the
committed file can be made again. Use it as the pattern for writing the draws of a real sampler.
"""
import os

import numpy as np

from pyantigen.engine import Prediction_members as PM

TRUTH = {"k_A_to_B": 0.35, "k_B_to_C": 0.07, "SF": 1.6}              # as in make_flipflop_data.py
N, SD, SEED = 40, 0.05, 20261219

if __name__ == "__main__":
    z = np.random.default_rng(SEED).standard_normal((N, len(TRUTH)))
    members = [PM.member(0, TRUTH)]
    members += [PM.member(1 + i, {n: round(v * float(np.exp(SD * z[i, j])), 8) for j, (n, v) in enumerate(TRUTH.items())}, f"draw {i}") for i in range(N)]
    data = PM.make("chain", list(TRUTH), ["log10"] * len(TRUTH), members, source={"note": "made-up draws for the example, not a posterior (make_flipflop_draws.py)"},
                   selection={"rule": "independent lognormal draws", "sd": SD, "seed": SEED})
    data["provenance"] = {}
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Flipflop_draws.json")
    PM.write(out, data)
    print(f"{N} draws and the optimum -> {out}")
