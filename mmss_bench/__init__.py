"""MMSS-Bench: Multi-Modal Semantic Segmentation Robustness Benchmark."""

from .metrics_summary import (
    bernoulli_combination_probability,
    compute_emm_rmm_summary,
    format_combination_key,
)
from .perturbations import (
    NM_PRESETS,
    add_gaussian_noise,
    add_salt_and_pepper_noise,
    apply_emm,
    apply_nm,
    apply_rmm,
    enumerate_missing_combinations,
    normalize_modality_name,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "NM_PRESETS",
    "add_gaussian_noise",
    "add_salt_and_pepper_noise",
    "apply_emm",
    "apply_nm",
    "apply_rmm",
    "bernoulli_combination_probability",
    "compute_emm_rmm_summary",
    "enumerate_missing_combinations",
    "format_combination_key",
    "normalize_modality_name",
]
