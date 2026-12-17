"""Collect private verification material in the ORIGINAL server training environment."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="*", default=[], help="Original final experiment directories")
    parser.add_argument("--data", nargs="*", default=[], help="Original dataset YAML files")
    parser.add_argument("--weights", nargs="*", default=[], help="Record checkpoint hashes; do not copy weights")
    parser.add_argument("--output", default="private_server_audit")
    args = parser.parse_args()
    from bfrnet.runtime import capture_environment
    import ultralytics
    dest = Path(args.output)
    dest.mkdir(parents=True, exist_ok=True)
    capture_environment(dest / "environment.json")
    frozen = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (dest / "pip-freeze.txt").write_text(frozen, encoding="utf-8")
    report = {"ultralytics_file": ultralytics.__file__, "ultralytics_version": ultralytics.__version__,
              "run_files": [], "weight_hashes": [], "data_files": []}
    for i, run in enumerate(args.runs):
        source = Path(run)
        for name in ("args.yaml", "results.csv"):
            p = source / name
            if not p.is_file():
                raise FileNotFoundError(p)
            q = dest / f"run_{i}" / name
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, q)
            report["run_files"].append({"source": str(p.resolve()), "copy": str(q)})
    for i, data in enumerate(args.data):
        source = Path(data)
        q = dest / f"dataset_{i}.yaml"
        shutil.copy2(source, q)
        report["data_files"].append({"source": str(source.resolve()), "copy": str(q)})
    for weights in args.weights:
        p = Path(weights)
        digest = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        report["weight_hashes"].append({"file": str(p.resolve()), "sha256": digest.hexdigest()})
    (dest / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Collected PRIVATE verification material in {dest}. Do not upload it to GitHub unchanged.")


if __name__ == "__main__":
    main()
