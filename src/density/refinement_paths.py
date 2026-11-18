import os
from pathlib import Path


def refinement_storage() -> Path:
    """Storage shared by refinement, its reports, and the Coot viewer."""
    return Path(os.environ.get("ZN_REFINEMENT_STORAGE", r"D:\zn_analysis_data")).resolve()
