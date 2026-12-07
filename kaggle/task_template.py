# runs on a kaggle cpu session. scripts/kaggle_run.py fills in JOB and pushes this file as a script kernel.
# makes the data splits the task needs, runs its commands, and keeps everything under outputs/ as notebook output.
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

JOB = json.loads("""__JOB__""")
# work outside /kaggle/working so only outputs/ is saved, not the clone and its data
os.chdir("/tmp")


def sh(cmd: str) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


if subprocess.run("git ls-remote --heads " + JOB["repo"], shell=True, capture_output=True).returncode != 0:
    raise SystemExit("no internet in this session, check phone verification")
sh(f"git clone --depth 1 -b {JOB['branch']} {JOB['repo']} repo")
sh("cd repo && git log -1 --oneline")
# results go straight to the saved folder, so a run stopped at the 12 h limit keeps every finished split
Path("/kaggle/working/outputs").mkdir(parents=True, exist_ok=True)
if not Path("repo/outputs").exists():
    os.symlink("/kaggle/working/outputs", "repo/outputs")
sh("cd repo && pip install -q -e '.[mcmc]' zuko")
# trained checkpoints from the attached private dataset, files named <run>__<file>
for run in JOB.get("checkpoints", []):
    found = {p.name.split("__", 1)[1]: p for p in Path("/kaggle/input").rglob(f"{run}__*")}
    if set(found) != {"best.pt", "config.json"}:
        raise SystemExit(f"checkpoint files missing for {run}: {sorted(found)}")
    target = Path("repo/outputs/val_eval") / run
    target.mkdir(parents=True, exist_ok=True)
    for name, path in found.items():
        shutil.copy(path, target / name)
    print(f"checkpoint {run} sha256 {hashlib.sha256((target / 'best.pt').read_bytes()).hexdigest()[:16]}", flush=True)
data_dir = f"data/sims/{JOB['data']}"
sh(f"cd repo && python scripts/generate_data.py --config configs/data/{JOB['data']}.json --out {data_dir} "
   f"--splits {' '.join(JOB['splits'])}")
# fingerprint of the first split, to confirm it matches the local copy
sh(f"cd repo && python -c \"import hashlib, numpy as np; from cuspcore.data.store import load_split; "
   f"d = load_split('{data_dir}', '{JOB['splits'][0]}'); "
   f"print('fingerprint', hashlib.sha256(np.ascontiguousarray(d['theta'][:200]).tobytes()).hexdigest()[:16])\"")
for cmd in JOB["commands"]:
    sh(f"cd repo && {cmd}")
if not Path("repo/outputs").is_symlink():  # outputs came with the clone, copy them at the end
    sh("cp -r repo/outputs/. /kaggle/working/outputs/")
