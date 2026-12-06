"""launch training runs on a kaggle gpu from the terminal and fetch the results.

    python scripts/kaggle_run.py push --data small --experiments transformer_nsf
    python scripts/kaggle_run.py status --data small --experiments transformer_nsf
    python scripts/kaggle_run.py fetch --data small --experiments transformer_nsf

needs the kaggle cli (pip install -e ".[kaggle]") and credentials: KAGGLE_API_TOKEN or ~/.kaggle/kaggle.json.
the code that runs is the pushed branch on github, so push your commits first.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/ushbafatima/dl-project.git"


def kaggle_user(arg: str | None) -> str:
    if arg:
        return arg
    token = Path.home() / ".kaggle" / "kaggle.json"
    if token.exists():
        return json.loads(token.read_text())["username"]
    # access tokens (KAGGLE_API_TOKEN) carry no file, ask the cli who we are
    view = subprocess.run([kaggle_exe(), "config", "view"], capture_output=True, text=True).stdout
    for line in view.splitlines():
        if "username:" in line:
            return line.split("username:")[1].strip()
    raise SystemExit("no kaggle credentials, set KAGGLE_API_TOKEN or create ~/.kaggle/kaggle.json")


def kernel_slug(data: str, experiments: list[str]) -> str:
    return f"cuspcore-{data}-{'-'.join(experiments)}".replace("_", "-")[:50].rstrip("-")


def build(args, user: str, slug: str) -> Path:
    out = ROOT / "outputs" / "kaggle_push" / slug
    out.mkdir(parents=True, exist_ok=True)
    job = {"repo": REPO_URL, "branch": args.branch, "data": args.data,
           "experiments": args.experiments, "max_minutes": args.max_minutes}
    template = (ROOT / "kaggle" / "job_template.py").read_text()
    (out / "job.py").write_text(template.replace("__JOB__", json.dumps(job)))
    meta = {"id": f"{user}/{slug}", "title": slug, "code_file": "job.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    return out


def kaggle_exe() -> str:
    # prefer the cli installed next to this python, so it works without activating the venv
    exe = shutil.which("kaggle", path=str(Path(sys.executable).parent)) or shutil.which("kaggle")
    if exe is None:
        raise SystemExit('kaggle cli not found, run: pip install -e ".[kaggle]"')
    return exe


def kaggle(*cmd: str) -> None:
    subprocess.run([kaggle_exe(), *cmd], check=True)


def fetch(user: str, slug: str) -> None:
    tmp = ROOT / "outputs" / "kaggle_output" / slug
    kaggle("kernels", "output", f"{user}/{slug}", "-p", str(tmp), "-o")
    for run in (tmp / "runs").glob("*"):
        target = ROOT / "outputs" / "runs" / run.name
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(run, target)
        print(f"results in {target}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["push", "status", "fetch"])
    parser.add_argument("--data", default="small")
    parser.add_argument("--experiments", nargs="+", required=True)
    parser.add_argument("--branch", default="main")
    parser.add_argument("--max-minutes", type=int, default=600)
    parser.add_argument("--user", default=None)
    args = parser.parse_args()

    user, slug = kaggle_user(args.user), kernel_slug(args.data, args.experiments)
    if args.action == "push":
        kaggle("kernels", "push", "-p", str(build(args, user, slug)))
    elif args.action == "status":
        kaggle("kernels", "status", f"{user}/{slug}")
    else:
        fetch(user, slug)


if __name__ == "__main__":
    main()
