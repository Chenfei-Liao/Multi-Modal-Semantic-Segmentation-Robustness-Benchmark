"""Sensor failure perturbations for EMM, RMM, and NM scenarios."""

from __future__ import annotations

import itertools
import math
from typing import Dict, List, Optional, Sequence, Tuple, Union

# Default noisy modality presets matching the CVPRW 2025 paper:
# Low (level 0), Mid (level 1), High (level 2)
NM_PRESETS: Dict[str, Dict[str, float]] = {
    "low": {"density": 0.05, "std": 0.1},
    "mid": {"density": 0.10, "std": 0.2},
    "high": {"density": 0.20, "std": 0.5},
}

NM_LEVEL_ALIASES: Dict[str, str] = {
    "0": "low",
    "low": "low",
    "1": "mid",
    "mid": "mid",
    "medium": "mid",
    "2": "high",
    "high": "high",
}

_MODALITY_ALIAS_MAP: Dict[str, str] = {
    "img": "RGB",
    "rgb": "RGB",
    "image": "RGB",
    "depth": "D",
    "d": "D",
    "event": "E",
    "e": "E",
    "events": "E",
    "lidar": "L",
    "l": "L",
    "thermal": "T",
    "t": "T",
    "aolp": "A",
    "dolp": "DoLP",
    "nir": "N",
}


def normalize_modality_name(name: str) -> str:
    """Normalize dataset modality tokens (e.g., 'img' -> 'RGB', 'depth' -> 'D')."""
    key = name.strip().lower()
    return _MODALITY_ALIAS_MAP.get(key, name.strip())


def resolve_nm_level(level: Union[str, int]) -> Tuple[str, float, float]:
    """Resolve noise level ('low'/'mid'/'high' or 0/1/2) to (canonical_name, density, std)."""
    key = str(level).strip().lower()
    if key not in NM_LEVEL_ALIASES:
        raise ValueError(
            f"Unsupported NM level '{level}'. Expected one of: low, mid, high, 0, 1, 2."
        )
    canonical = NM_LEVEL_ALIASES[key]
    preset = NM_PRESETS[canonical]
    return canonical, preset["density"], preset["std"]


def enumerate_missing_combinations(
    modalities: Sequence[str],
    include_all_missing: bool = False,
) -> List[Tuple[str, ...]]:
    """Enumerate all valid combinations of missing/corrupted modalities.

    By default, excludes the all-missing case (k == N), yielding 2^N - 1 combinations
    (15 combinations for 4 modalities: k = 0, 1, 2, 3).
    """
    n_modalities = len(modalities)
    max_missing = n_modalities + 1 if include_all_missing else n_modalities
    combos: List[Tuple[str, ...]] = []
    for num_missing in range(max_missing):
        combos.extend(itertools.combinations(modalities, num_missing))
    return combos


def _make_generator(device, seed: Optional[int]):
    import torch

    if seed is None:
        return None
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    return gen


def apply_emm(
    images: Sequence,
    modalities: Sequence[str],
    missing_modalities: Sequence[str],
):
    """Apply Entire-Missing Modality (EMM): zero out every missing modality tensor."""
    import torch

    missing_set = set(missing_modalities)
    perturbed = []
    for modal, tensor in zip(modalities, images):
        if modal in missing_set:
            perturbed.append(torch.zeros_like(tensor))
        else:
            perturbed.append(tensor)
    return perturbed


def apply_rmm(
    images: Sequence,
    modalities: Sequence[str],
    missing_modalities: Sequence[str],
    ratio: float = 0.5,
    seed: Optional[int] = None,
):
    """Apply Random-Missing Modality (RMM): randomly zero out ratio `r` of pixels."""
    import torch

    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"RMM ratio must be in [0, 1], got {ratio}.")

    missing_set = set(missing_modalities)
    perturbed = []
    for idx, (modal, tensor) in enumerate(zip(modalities, images)):
        if modal in missing_set and ratio > 0.0:
            gen = _make_generator(tensor.device, None if seed is None else seed + idx * 10007)
            mask = torch.rand(tensor.shape, device=tensor.device, generator=gen) < ratio
            out = tensor.clone()
            out[mask] = 0
            perturbed.append(out)
        else:
            perturbed.append(tensor)
    return perturbed


def add_salt_and_pepper_noise(
    image,
    density: float = 0.05,
    seed: Optional[int] = None,
    *, generator=None,
):
    """Add salt-and-pepper noise to a tensor using PyTorch-version-safe tuple indexing."""
    import torch

    if density <= 0.0:
        return image.clone()

    noisy_image = image.clone()
    total_elems = image.numel()
    num_salt = int(math.ceil(density * total_elems * 0.5))
    num_pepper = int(math.ceil(density * total_elems * 0.5))

    gen = generator if generator is not None else _make_generator(image.device, seed)
    draw_device = gen.device if gen is not None else image.device
    max_val = image.max()
    min_val = image.min()

    salt_coords = tuple(
        torch.randint(0, dim_size, (num_salt,), device=draw_device, generator=gen)
        for dim_size in image.shape
    )
    noisy_image[salt_coords] = max_val

    pepper_coords = tuple(
        torch.randint(0, dim_size, (num_pepper,), device=draw_device, generator=gen)
        for dim_size in image.shape
    )
    noisy_image[pepper_coords] = min_val
    return noisy_image


def add_gaussian_noise(
    tensor,
    mean: float = 0.0,
    std: float = 0.1,
    seed: Optional[int] = None,
):
    """Add Gaussian noise directly on `tensor.device`."""
    import torch

    if std <= 0.0 and mean == 0.0:
        return tensor.clone()

    gen = _make_generator(tensor.device, seed)
    noise = torch.randn(tensor.shape, dtype=tensor.dtype, device=tensor.device, generator=gen)
    return tensor + noise * std + mean


def apply_nm(
    images: Sequence,
    modalities: Sequence[str],
    density: float = 0.05,
    std: float = 0.1,
    gaussian_exclude: Sequence[str] = ("E", "event"),
    seed: Optional[int] = None,
    *,
    noise_scope: str = "sample",
    generator=None,
):
    """Apply Noisy Modality (NM) perturbation.

    Following the paper's protocol:
    - Salt-and-pepper noise is injected into all modalities.
    - Gaussian noise is injected into non-event modalities (RGB, D, L by default).
    """
    exclude_norm = {normalize_modality_name(m) for m in gaussian_exclude}
    if noise_scope == "sample":
        import torch

        if generator is None:
            generator = _make_generator("cpu", seed) or torch.default_generator
        # Match the 2025 CPU draw order for one image: all S&P draws first,
        # then Gaussian draws. Keep the singleton batch axis in coordinate draws.
        outputs = [torch.empty_like(x) for x in images]
        for i in range(images[0].shape[0]):
            for out, x in zip(outputs, images):
                out[i:i+1] = add_salt_and_pepper_noise(x[i:i+1], density, generator=generator)
            for modal, out in zip(modalities, outputs):
                if normalize_modality_name(modal) not in exclude_norm and std > 0:
                    noise = torch.randn(out[i:i+1].shape, device="cpu", generator=generator)
                    out[i:i+1] += (noise * std).to(out.device)
        return outputs
    if noise_scope != "batch":
        raise ValueError(f"Unknown NM noise scope: {noise_scope}")

    # Legacy: extrema and random coordinates span the entire device batch.
    perturbed = []
    for idx, (modal, tensor) in enumerate(zip(modalities, images)):
        sp_seed = None if seed is None else seed + idx * 10007
        g_seed = None if seed is None else seed + idx * 10007 + 5003
        noisy = add_salt_and_pepper_noise(tensor, density=density, seed=sp_seed)
        if normalize_modality_name(modal) not in exclude_norm:
            noisy = add_gaussian_noise(noisy, mean=0.0, std=std, seed=g_seed)
        perturbed.append(noisy)
    return perturbed
