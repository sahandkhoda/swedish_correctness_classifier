
"""
GENERAL PREDICTION ENTRY POINT

Selects and executes the appropriate dataset-specific
prediction implementation.

Dataset selection is controlled by config/root_config.py.
"""

import runpy

from config.root_config import DATASET


# ============================================================
# 1. DATASET IMPLEMENTATION REGISTRY
# ============================================================

PREDICTION_MODULES = {
    "superlim": "predict_dir.predict_superlim",
    "scala": "predict_dir.predict_scala",
}


# ============================================================
# 2. SELECT PREDICTION IMPLEMENTATION
# ============================================================

def get_prediction_module():
    """
    Return the prediction module corresponding to DATASET.
    """

    dataset = DATASET.strip().lower()

    if dataset not in PREDICTION_MODULES:

        supported = ", ".join(PREDICTION_MODULES.keys())

        raise ValueError(
            f"Unsupported dataset: '{DATASET}'. "
            f"Supported datasets: {supported}"
        )

    return PREDICTION_MODULES[dataset]


# ============================================================
# 3. EXECUTE PREDICTION
# ============================================================

def main():

    module = get_prediction_module()

    print("=" * 60)
    print("GENERAL PREDICTION ENTRY POINT")
    print("=" * 60)

    print(f"Selected dataset: {DATASET}")
    print(f"Prediction implementation: {module}")

    print("=" * 60)

    # Execute the selected dataset-specific implementation.
    #
    # Command-line arguments are forwarded through sys.argv.

    runpy.run_module(
        module,
        run_name="__main__"
    )


# ============================================================
# 4. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
