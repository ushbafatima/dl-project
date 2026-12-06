# runs on kaggle. scripts/kaggle_run.py fills in JOB and pushes this file as a script kernel.
import json
import subprocess

JOB = json.loads("""__JOB__""")


def sh(cmd: str) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


# fail fast: gpu and internet need a phone-verified kaggle account
if subprocess.run("nvidia-smi", shell=True).returncode != 0:
    raise SystemExit("no gpu in this session, check phone verification and the accelerator setting")
if subprocess.run("git ls-remote --heads " + JOB["repo"], shell=True, capture_output=True).returncode != 0:
    raise SystemExit("no internet in this session, check phone verification")
sh(f"git clone --depth 1 -b {JOB['branch']} {JOB['repo']} repo")
sh(f"cd repo && git log -1 --oneline")
sh(f"cd repo && MAX_MINUTES={JOB['max_minutes']} bash kaggle/run_sweep.sh {JOB['data']} {' '.join(JOB['experiments'])}")
