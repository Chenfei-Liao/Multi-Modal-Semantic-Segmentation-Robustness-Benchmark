"""Probabilistic metric aggregation for EMM and RMM scenarios."""

from __future__ import annotations

from typing import Dict, Mapping, Sequence, Tuple


def format_combination_key(missing_modalities: Sequence[str]) -> str:
    """Convert a tuple of missing modalities into a readable key."""
    if not missing_modalities:
        return "None (Full)"
    return "+".join(missing_modalities)


def bernoulli_combination_probability(num_missing: int, num_modalities: int, p: float) -> float:
    """Unnormalized Bernoulli probability p^k * (1 - p)^(N - k) for a specific combination."""
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"Failure probability p must be in [0, 1], got {p}.")
    if num_missing < 0 or num_missing > num_modalities:
        raise ValueError(
            f"num_missing ({num_missing}) must be in [0, num_modalities ({num_modalities})]."
        )
    return (p ** num_missing) * ((1.0 - p) ** (num_modalities - num_missing))


def compute_emm_rmm_summary(
    combo_results: Mapping[Tuple[str, ...], Mapping[str, float]],
    num_modalities: int,
    failure_probs: Sequence[float] = (0.2, 0.1, 0.05),
) -> Dict[str, Dict[str, float]]:
    """Compute Avg (uniform) and Bernoulli-Expectation metrics across combinations.

    Args:
        combo_results: Mapping from missing_modalities tuple -> {'miou', 'mf1', 'macc', ...}.
        num_modalities: Total number of modalities N.
        failure_probs: Independent per-modality failure probabilities p.

    Returns:
        Dictionary containing:
        - 'mean': {'miou', 'mf1', 'macc'}
        - 'expectation': {f'p={p:g}': {'miou', 'mf1', 'macc', 'p', 'total_prob'}}
    """
    if not combo_results:
        raise ValueError("combo_results cannot be empty.")

    count = len(combo_results)
    mean_summary = {
        "miou": round(sum(float(v["miou"]) for v in combo_results.values()) / count, 4),
        "mf1": round(sum(float(v["mf1"]) for v in combo_results.values()) / count, 4),
        "macc": round(sum(float(v["macc"]) for v in combo_results.values()) / count, 4),
    }

    expectations: Dict[str, Dict[str, float]] = {}
    for p in failure_probs:
        total_prob = 0.0
        exp_miou = 0.0
        exp_mf1 = 0.0
        exp_macc = 0.0

        for missing_modalities, metrics in combo_results.items():
            prob = bernoulli_combination_probability(len(missing_modalities), num_modalities, p)
            total_prob += prob
            exp_miou += float(metrics["miou"]) * prob
            exp_mf1 += float(metrics["mf1"]) * prob
            exp_macc += float(metrics["macc"]) * prob

        if total_prob > 0.0:
            exp_miou /= total_prob
            exp_mf1 /= total_prob
            exp_macc /= total_prob

        key = f"p={p:g}"
        expectations[key] = {
            "p": float(p),
            "total_prob": round(total_prob, 8),
            "miou": round(exp_miou, 4),
            "mf1": round(exp_mf1, 4),
            "macc": round(exp_macc, 4),
        }

    return {
        "mean": mean_summary,
        "expectation": expectations,
    }
