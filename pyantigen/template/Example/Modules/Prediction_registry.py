"""The project's predictions: which figure gets a band, from which parameter vectors, and how it is reduced and drawn. Run one with ``python Model_predict.py KEY STAGE``.

A definition is a plain dict; its fields are checked and described by ``pyantigen.engine.Prediction_spec`` (PyAntiGen docs/PREDICTION.md). Paths are relative to the project's root.
"""

PREDICTION_REGISTRY = {
    # Runs as it is, without a fit. The draws are made up (data/make_flipflop_draws.py): a spread around the values that generated data/Flipflop.csv, NOT a posterior. They show what a band from a
    # sampler's draws looks like and the file such draws go in.
    "flipflop_draws": {
        "pyantigen_prediction": 1,
        "title": "Flip-flop curves with a percentile band from 40 made-up draws",
        "figure": "Flipflop",                                                          # a key of EXPERIMENT_dict in Model_run.py
        "source": {"kind": "file", "path": "data/Flipflop_draws.json"},
        "reduce": {"method": "percentile", "q": [0.025, 0.975]},
        "plot": {"note": "Shaded: 2.5 to 97.5 % of 40 made-up draws (an example, not a fit)"},
    },
    # A band from a stored profile likelihood (Model_run.py --optimize ... --backend amici --diagnostics PROFILE_ONLY), once there is one: the folder that holds meta.json.
    # "flipflop_profile": {
    #     "pyantigen_prediction": 1,
    #     "figure": "Flipflop",
    #     "source": {"kind": "profile", "store": "results/Example/profiles/<run>/amici"},
    # },
}
