from pathlib import Path    # file and directory path handling

# Resolve paths relative to this script rather than the
# directory from which Python happens to be executed.
ROOT_DIR = Path(__file__).resolve().parent.parent

# Data directory
DATA_DIR = ROOT_DIR / "data"