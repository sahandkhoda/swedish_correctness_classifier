
"""
GENERAL EVALUATION ENTRY POINT

Selects and executes the appropriate dataset-specific
evaluation implementation.

Dataset selection is controlled by config/root_config.py.
"""

import runpy

from config.root_config import DATASET


# ============================================================
# 1. DATASET IMPLEMENTATION REGISTRY
# ============================================================

EVALUATION_MODULES = {
    "superlim": "evaluate_dir.evaluate_superlim",
    "scala": "evaluate_dir.evaluate_scala",
}


# ============================================================
# 2. SELECT EVALUATION IMPLEMENTATION
# ============================================================

def get_evaluation_module():
    """
    Return the evaluation module corresponding to DATASET.
    """

    dataset = DATASET.strip().lower()

    if dataset not in EVALUATION_MODULES:

        supported = ", ".join(EVALUATION_MODULES.keys())

        raise ValueError(
            f"Unsupported dataset: '{DATASET}'. "
            f"Supported datasets: {supported}"
        )

    return EVALUATION_MODULES[dataset]


# ============================================================
# 3. EXECUTE EVALUATION
# ============================================================

def main():

    module = get_evaluation_module()

    print("=" * 60)
    print("GENERAL EVALUATION ENTRY POINT")
    print("=" * 60)

    print(f"Selected dataset: {DATASET}")
    print(f"Evaluation implementation: {module}")

    print("=" * 60)

    # Execute the selected dataset-specific implementation.
    #
    # The evaluation module imports the corresponding
    # dataset-specific prediction implementation.

    runpy.run_module(
        module,
        run_name="__main__"
    )


# ============================================================
# 4. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
