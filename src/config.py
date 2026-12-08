from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SEED = 0

DATA = PROJECT_ROOT / "curated_data"
RESULTS = PROJECT_ROOT / "results"
FOLDS = DATA / "folds"
FOLDS_FILE = DATA / "folds" / "fold_assignments_team.csv"