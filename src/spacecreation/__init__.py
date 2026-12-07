"""Space-creation analysis package (core logic generated from the notebook)."""
# joblib (used by scikit-learn) can't count physical cores on some Windows machines and prints a long, harmless
# traceback the first time a model predicts. One below the logical core count makes it skip that count entirely.
import os as _os
import warnings as _warnings
_os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (_os.cpu_count() or 2) - 1)))
_warnings.filterwarnings("ignore", message="Could not find the number of physical cores")

