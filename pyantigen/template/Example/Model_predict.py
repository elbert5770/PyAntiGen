"""Prediction bands: ``python Model_predict.py KEY STAGE`` for the definitions in ``Modules/Prediction_registry.py``.

    python Model_predict.py                          # the definitions
    python Model_predict.py flipflop_draws check     # what it would do; then: members, run, band, plot
    python Model_predict.py all status

The stages are the engine's (pyantigen.engine.Prediction_command; docs/PREDICTION.md of PyAntiGen). This script only gives them the project: the definitions, the figures, and the model a figure runs on.
"""
from AntiGen_paths import MODEL_NAME, REPO_ROOT
from Model_generate import update_antimony_model
from Model_run import EXPERIMENT_dict
from Modules.Prediction_registry import PREDICTION_REGISTRY


def settings(figure, generate):
    """The run settings of ``Model_run.py --simulate figure``; with *generate* the model files are written first."""
    if generate:
        update_antimony_model()
    return {"run_steady_state_first": False, "Verbose": True, "save_SBML?": False, "MODEL_NAME": MODEL_NAME, "REPO_ROOT": REPO_ROOT, "backend": "roadrunner"}


if __name__ == "__main__":
    from pyantigen.engine.Prediction_command import main
    main(PREDICTION_REGISTRY, EXPERIMENT_dict, settings)
