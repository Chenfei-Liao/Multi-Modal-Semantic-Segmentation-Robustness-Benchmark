"""Official four-modality DELIVER checkpoints. Never overwrite existing files."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

# Backbone, public URL, SHA-256 of the upstream checkpoint.
PRESETS = {
    "CMNeXt": (
        "CMNeXt-B2",
        "https://huggingface.co/InSAI-Lab/CMNeXt/resolve/main/DELIVER/cmnext_b2_deliver_rgbdel.pth",
        "145d04a96c56aa1fa66b3c2e9290778259f5f8194268bc382943d95ab5a66e47",
    ),
    "GeminiFusion": (
        "GeminiFusionBackbone-B2",
        "https://github.com/JiaDingCN/GeminiFusion/releases/download/DeLiVER_V2/geminifusion_b2_deliver_rgbdel.pth",
        "bd61b4b250c86cfe066e14289337bb5eff623c1b6f51ced44cf4143c5fad084a",
    ),
    "StitchFusion": (
        "StitchFusion-B2",
        "https://drive.google.com/uc?id=1ZDPTffLADXB6EsqUgrUWew1sOVLRCEiZ",
        "830e4e1e01f3640e8cb286cb62be843f0e857fd41d6e3496852adf0deec1cf71",
    ),
}


def _digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def official_checkpoint(name, directory=Path("output/DELIVER")):
    _, url, expected = PRESETS[name]
    target = directory / f"{name.lower()}_b2_deliver_rgbdel.pth"
    if target.exists():
        if _digest(target) != expected:
            raise ValueError(
                f"{target} is not the official checkpoint. Use --model-path for custom weights."
            )
        return target
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temp:
        partial = Path(temp) / target.name
        print(f"Downloading {name} from {url}", flush=True)
        if name == "StitchFusion":
            import gdown

            gdown.download(url, str(partial), use_cookies=False)
        else:
            urlretrieve(url, partial)
        if not partial.is_file() or _digest(partial) != expected:
            raise ValueError(f"Failed checkpoint verification for {name}: {url}")
        partial.replace(target)
    return target
