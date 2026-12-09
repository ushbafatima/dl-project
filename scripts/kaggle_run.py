"""launch training runs on a kaggle gpu from the terminal and fetch the results.

    python scripts/kaggle_run.py push --data small --experiments transformer_nsf
    python scripts/kaggle_run.py status --data small --experiments transformer_nsf
    python scripts/kaggle_run.py fetch --data small --experiments transformer_nsf

cpu tasks (no gpu, run next to a gpu job) are named in TASKS:
    python scripts/kaggle_run.py push --task validate_mcmc --branch feature/mcmc-baselines
    python scripts/kaggle_run.py fetch --task validate_mcmc

tasks that evaluate trained models need their checkpoints on kaggle first (a private dataset):
    python scripts/kaggle_run.py upload --task eval_val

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

TEST_SPLITS = ["test", "test_dc14", "test_exact", "test_inner_bias", "test_noncircular"]
VAL_SPLITS = ["val", "val_inner_bias", "val_noncircular"]
CANDIDATES = ["transformer_flow_matching_full", "transformer_nsf_full", "deepset_nsf_full",
              "transformer_nsf", "transformer_nsf_aug"]
SHIFT_SPLITS = ["test_shift_ml", "test_shift_mass", "test_shift_errors", "test_shift_cores", "test_shift_cusps"]
ENSEMBLE = ["transformer_flow_matching_full", "transformer_flow_matching_full_seed1", "transformer_flow_matching_full_seed2"]
CHECKPOINT_DATASET = "cuspcore-checkpoints"
GPU_SHAPE = "NvidiaTeslaT4"
CHECKPOINT_FILES = ("best.pt", "config.json")

# cpu tasks: data config, splits to generate, commands run from the repo root. outputs/ is kept.
TASKS = {
    "validate_mcmc": {"data": "small", "splits": ["val"], "commands": [
        "python -W ignore scripts/validate_mcmc.py calibration --n 200",
        "python -W ignore scripts/validate_mcmc.py agreement --n 12 --n-dynesty 4",
    ]},
    "validate_mcmc_60k": {"data": "small", "splits": ["val"], "commands": [
        "python -W ignore scripts/validate_mcmc.py calibration --n 200 --max-steps 60000 --out outputs/validation/steps60k",
    ]},
    **{f"mcmc_{p}": {"data": "small", "splits": TEST_SPLITS, "commands": [
        f"python -W ignore scripts/run_mcmc_baselines.py --profiles {p} --n-galaxies 500 --max-steps 60000",
    ]} for p in ("nfw", "burkert", "gnfw")},
    # gnfw one split per job: same seed and settings per split, so identical results, each far under 12 h
    **{f"mcmc_gnfw_{s}": {"data": "small", "splits": [s], "commands": [
        f"python -W ignore scripts/run_mcmc_baselines.py --profiles gnfw --splits {s} --n-galaxies 500 --max-steps 60000",
    ]} for s in TEST_SPLITS},
    "mcmc_variants": {"data": "small", "splits": ["test"], "commands": [
        f"python -W ignore scripts/run_mcmc_baselines.py --variant {v} --splits test --n-galaxies 500 --max-steps 60000"
        for v in ("fixed_geometry", "fixed_ml")
    ]},
    # distance-factor sbc failure at 60k: per-galaxy ranks for the two failing profiles
    "mcmc_ranks": {"data": "small", "splits": ["val"], "commands": [
        "python -W ignore scripts/validate_mcmc.py calibration --n 200 --max-steps 60000 --profiles nfw gnfw "
        "--out outputs/validation/ranks60k",
    ]},
    # gp baseline with the physical slope condition, on val galaxies (coverage, rmse, rejection rate, time)
    "gp_val": {"data": "small", "splits": ["val"], "commands": [
        "python -W ignore scripts/run_mcmc_baselines.py --profiles gp --splits val --n-galaxies 100 "
        "--max-steps 60000 --out outputs/validation/gp_val",
    ]},
    # gp baseline on the test splits (protocol 5.4), one split per job like gnfw
    **{f"gp_{s}": {"data": "small", "splits": [s], "commands": [
        f"python -W ignore scripts/run_mcmc_baselines.py --profiles gp --splits {s} --n-galaxies 500 --max-steps 60000",
    ]} for s in TEST_SPLITS},
    # sparc baselines (protocol 8) with the network's priors
    "sparc_baselines": {"data": "small", "splits": ["val"], "commands": [
        "python scripts/download_sparc.py",
        "python -W ignore scripts/sparc_baselines.py --profiles nfw burkert gnfw gp",
    ]},
    # laplace baselines again, now saving slope draws for the bootstrap (replaces outputs/runs/baseline_*)
    "laplace": {"data": "small", "splits": TEST_SPLITS, "commands": [
        "python -W ignore scripts/fit_baselines.py",
    ]},
    # larger mcmc calibration, acceptance rule of protocol 5.2: 500 new mocks per profile, seed 1
    **{f"sbc500_{p}": {"data": "small", "splits": ["val"], "commands": [
        f"python -W ignore scripts/validate_mcmc.py calibration --n 500 --seed 1 --max-steps 60000 --profiles {p} "
        f"--out outputs/validation/sbc500/{p}",
    ]} for p in ("nfw", "burkert", "gnfw")},
    # nfw vs burkert bayes factors, protocol 5.3: 50 test galaxies, 3 independent repeats, one job each
    **{f"dynesty_{r}": {"data": "small", "splits": ["test"], "commands": [
        f"python -W ignore scripts/bayes_factors.py --split test --n 50 --repeat {r}",
    ]} for r in range(3)},
    # final model results in one gpu session: the seed ensemble on test and prior-shift splits, the fixed-m/l
    # network on its own split, and every network on sparc (ensemble, sensitivity model, fixed m/l)
    "final_gpu": {"data": "small", "gpu": True, "checkpoints": ENSEMBLE + ["transformer_flow_matching_full_aug",
                                                                         "transformer_flow_matching_full_fixed_ml"],
                  "splits": TEST_SPLITS + SHIFT_SPLITS + ["test_fixed_ml", "train"], "commands": [
        f"python -W ignore scripts/eval_ensemble.py --runs {' '.join('outputs/val_eval/' + r for r in ENSEMBLE)} "
        f"--splits {' '.join(TEST_SPLITS + SHIFT_SPLITS)} --out outputs/runs/ensemble_fm",
        "python -W ignore scripts/evaluate.py --run outputs/val_eval/transformer_flow_matching_full_fixed_ml "
        "--data-dir data/sims/small --splits test_fixed_ml --log-prob-galaxies 500",
        "rm -rf outputs/val_eval/*/samples",
        "python scripts/download_sparc.py",
        f"python -W ignore scripts/sparc_network.py --runs {' '.join('outputs/val_eval/' + r for r in ENSEMBLE)} "
        "--n-samples 334 --out outputs/sparc/network",
        "python -W ignore scripts/sparc_network.py --runs outputs/val_eval/transformer_flow_matching_full_aug "
        "--out outputs/sparc/network_aug",
        "python -W ignore scripts/sparc_network.py --runs outputs/val_eval/transformer_flow_matching_full_fixed_ml "
        "--out outputs/sparc/network_fixed_ml",
    ]},
    # follow-ups that need fresh draws: weakness check with the seed ensemble (4.1c), and the fixed-m/l network with
    # per-galaxy draws on its own split and on the standard test galaxies, for the unpaired bootstrap of section 7
    "followup_gpu": {"data": "small", "gpu": True, "checkpoints": ENSEMBLE + ["transformer_flow_matching_full_fixed_ml"],
                     "splits": VAL_SPLITS + ["test", "test_fixed_ml"], "commands": [
        f"python -W ignore scripts/weakness_check.py --runs {' '.join('outputs/val_eval/' + r for r in ENSEMBLE)} "
        "--splits val val_inner_bias val_noncircular --n-samples 334 --out outputs/weakness/ensemble",
        "python -W ignore scripts/eval_ensemble.py --runs outputs/val_eval/transformer_flow_matching_full_fixed_ml "
        "--splits test_fixed_ml test --n-per-run 1000 --out outputs/runs/fixed_ml_eval",
    ]},
    # fire-2 external test (protocol 9): download and measure the dwarfs, then the ensemble on their mock curves
    "fire": {"data": "small", "splits": ["train"], "checkpoints": ENSEMBLE, "commands": [
        "pip install -q h5py",
        "python scripts/fire_profiles.py --out outputs/fire --work /tmp/fire",
        f"python -W ignore scripts/fire_check.py --runs {' '.join('outputs/val_eval/' + r for r in ENSEMBLE)} "
        "--profiles outputs/fire --out outputs/fire",
    ]},
    # exact-posterior check, final design (protocol 13): classifier two-sample test of the joint
    "joint_c2st": {"data": "full", "gpu": True, "checkpoints": ENSEMBLE, "splits": ["val", "test"], "commands": [
        f"python -W ignore scripts/joint_c2st.py --runs {' '.join('outputs/val_eval/' + r for r in ENSEMBLE)} "
        "--data-dir data/sims/full --out outputs/joint_c2st",
    ]},
    # m11q's dark-matter-only twin, the one twin of a selected fire galaxy (protocol 9)
    "fire_twin": {"data": "small", "splits": ["val"], "commands": [
        "pip install -q h5py",
        "python scripts/fire_profiles.py --galaxies --twins m11q_res880 --out outputs/fire --work /tmp/fire",
    ]},
    # exact-posterior check (protocol 13): train q with v_obs hidden, test it, then reference mcmc and comparison
    "exact_check": {"data": "full", "gpu": True, "checkpoints": ENSEMBLE, "splits": ["train", "val"], "commands": [
        "python scripts/generate_data.py --config configs/data/small.json --out data/sims/small --splits test",
        "python scripts/train.py --config configs/experiments/prior_no_vobs_nsf.json --data-dir data/sims/full "
        "--out outputs/runs/prior_no_vobs_nsf --resume --set max_minutes=300",
        f"python -W ignore scripts/exact_check.py --q outputs/runs/prior_no_vobs_nsf "
        f"--runs {' '.join('outputs/val_eval/' + r for r in ENSEMBLE)} --val-dir data/sims/full --chunk 100",
    ]},
    # model selection on val, all candidates in one environment. runs live in outputs/val_eval, apart from local runs
    "eval_val": {"data": "small", "splits": VAL_SPLITS, "gpu": True, "checkpoints": CANDIDATES, "commands": [
        f"python -W ignore scripts/evaluate.py --run outputs/val_eval/{r} --data-dir data/sims/small --splits {s}"
        for r in CANDIDATES for s in VAL_SPLITS
    ]},
}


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
    if args.task:
        job = {"repo": REPO_URL, "branch": args.branch, **TASKS[args.task]}
        template = (ROOT / "kaggle" / "task_template.py").read_text()
    else:
        job = {"repo": REPO_URL, "branch": args.branch, "data": args.data,
               "experiments": args.experiments, "max_minutes": args.max_minutes}
        template = (ROOT / "kaggle" / "job_template.py").read_text()
    (out / "job.py").write_text(template.replace("__JOB__", json.dumps(job)))
    gpu = not args.task or TASKS[args.task].get("gpu", False)
    datasets = [f"{user}/{CHECKPOINT_DATASET}"] if args.task and "checkpoints" in TASKS[args.task] else []
    meta = {"id": f"{user}/{slug}", "title": slug, "code_file": "job.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_internet": True,
            "dataset_sources": datasets, "competition_sources": [], "kernel_sources": []}
    if gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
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


def upload(user: str, runs: list[str]) -> None:
    # flat files <run>__<file>, the task rebuilds the run folders
    out = ROOT / "outputs" / "kaggle_push" / CHECKPOINT_DATASET
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for run in runs:
        for name in CHECKPOINT_FILES:
            shutil.copy(ROOT / "outputs" / "runs" / run / name, out / f"{run}__{name}")
    meta = {"title": CHECKPOINT_DATASET, "id": f"{user}/{CHECKPOINT_DATASET}", "licenses": [{"name": "CC0-1.0"}]}
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    exists = subprocess.run([kaggle_exe(), "datasets", "status", f"{user}/{CHECKPOINT_DATASET}"],
                            capture_output=True, text=True).returncode == 0
    if exists:
        kaggle("datasets", "version", "-p", str(out), "-m", "update checkpoints")
    else:
        kaggle("datasets", "create", "-p", str(out))  # private by default


def merge_outputs(src: Path, dst: Path) -> None:
    """copy files over ours, but metrics.json files join their per-split results instead of replacing them,
    so jobs that each ran one split of the same run add up."""
    for f in src.rglob("*"):
        if f.is_dir():
            continue
        target = dst / f.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        if f.name == "metrics.json" and target.exists():
            old, new = json.loads(target.read_text()), json.loads(f.read_text())
            if "splits" in old and "splits" in new:
                new["splits"] = {**old["splits"], **new["splits"]}
            target.write_text(json.dumps(new, indent=2))
        else:
            shutil.copy2(f, target)


def fetch(user: str, slug: str) -> None:
    tmp = ROOT / "outputs" / "kaggle_output" / slug
    kaggle("kernels", "output", f"{user}/{slug}", "-p", str(tmp), "-o")
    if (tmp / "outputs").exists():  # cpu task: merge its outputs/ into ours
        merge_outputs(tmp / "outputs", ROOT / "outputs")
        print(f"task outputs merged into {ROOT / 'outputs'}")
    for run in (tmp / "runs").glob("*"):
        target = ROOT / "outputs" / "runs" / run.name
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(run, target)
        print(f"results in {target}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["push", "status", "fetch", "upload"])
    parser.add_argument("--data", default="small")
    parser.add_argument("--experiments", nargs="+", default=None)
    parser.add_argument("--task", choices=list(TASKS), default=None)
    parser.add_argument("--branch", default="main")
    parser.add_argument("--max-minutes", type=int, default=600)
    parser.add_argument("--user", default=None)
    args = parser.parse_args()

    if bool(args.task) == bool(args.experiments):
        raise SystemExit("give either --experiments or --task")
    user = kaggle_user(args.user)
    slug = f"cuspcore-task-{args.task}".replace("_", "-") if args.task else kernel_slug(args.data, args.experiments)
    if args.action == "upload":
        upload(user, TASKS[args.task]["checkpoints"])
    elif args.action == "push":
        gpu = not args.task or TASKS[args.task].get("gpu", False)
        # a plain gpu request waited in a jammed batch queue for hours; asking for the t4 by name started at once
        extra = ("--accelerator", GPU_SHAPE) if gpu else ()
        kaggle("kernels", "push", "-p", str(build(args, user, slug)), *extra)
    elif args.action == "status":
        kaggle("kernels", "status", f"{user}/{slug}")
    else:
        fetch(user, slug)


if __name__ == "__main__":
    main()
