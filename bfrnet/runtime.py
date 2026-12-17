"""Record the actual runtime, rather than labeling a template as an environment lock."""
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path


def capture_environment(path):
    import torch
    data = {"python": sys.version, "platform": platform.platform(),
            "torch": torch.__version__, "cuda_build": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "cuda_available": torch.cuda.is_available(),
            "packages": sorted(f"{d.metadata['Name']}=={d.version}"
                               for d in importlib.metadata.distributions())}
    if torch.cuda.is_available():
        data["gpu"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    try:
        data["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        data["git_commit"] = None
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
