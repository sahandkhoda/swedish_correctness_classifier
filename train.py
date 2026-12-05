
"""
GENERAL TRAINING ENTRY POINT

Selects and executes the appropriate dataset-specific
training implementation.

Dataset selection is controlled by config/root_config.py.
"""

import runpy

from config.root_config import DATASET


# ============================================================
# 1. DATASET IMPLEMENTATION REGISTRY
# ============================================================

TRAINING_MODULES = {
    "superlim": "train_dir.train_superlim",
    "scala": "train_dir.train_scala",
}


# ============================================================
# 2. SELECT TRAINING IMPLEMENTATION
# ============================================================

def get_training_module():
    """
    Return the training module corresponding to DATASET.
    """

    dataset = DATASET.strip().lower()

    if dataset not in TRAINING_MODULES:

        supported = ", ".join(TRAINING_MODULES.keys())

        raise ValueError(
            f"Unsupported dataset: '{DATASET}'. "
            f"Supported datasets: {supported}"
        )

    return TRAINING_MODULES[dataset]


# ============================================================
# 3. EXECUTE TRAINING
# ============================================================

def main():

    module = get_training_module()

    print("=" * 60)
    print("GENERAL TRAINING ENTRY POINT")
    print("=" * 60)

    print(f"Selected dataset: {DATASET}")
    print(f"Training implementation: {module}")

    print("=" * 60)

    # Execute the dataset-specific module as a script.
    #
    # Its own imports, configuration and command-line
    # arguments are preserved.

    runpy.run_module(
        module,
        run_name="__main__"
    )


# ============================================================
# 4. ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
