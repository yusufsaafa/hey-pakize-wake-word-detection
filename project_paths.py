from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
AUGMENTED_DATA_DIR = PROJECT_ROOT / "data_aug"
RESULTS_DIR = PROJECT_ROOT / "results"


def project_path(*parts: str) -> Path:
    """Return an absolute path anchored at the repository root."""
    return PROJECT_ROOT.joinpath(*parts)


def resolve_path(path: str | Path) -> Path:
    """Resolve a CLI path from the current directory, then from project root."""
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()

    cwd_path = candidate.resolve()
    if cwd_path.exists():
        return cwd_path

    return (PROJECT_ROOT / candidate).resolve()
