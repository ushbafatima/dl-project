# runs on kaggle. scripts/kaggle_run.py fills in JOB and pushes this file as a script kernel.
import json
import subprocess

JOB = json.loads("""__JOB__""")


def sh(cmd: str) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh("nvidia-smi || true")
sh(f"git clone --depth 1 -b {JOB['branch']} {JOB['repo']} repo")
sh(f"cd repo && git log -1 --oneline")
sh(f"cd repo && MAX_MINUTES={JOB['max_minutes']} bash kaggle/run_sweep.sh {JOB['data']} {' '.join(JOB['experiments'])}")
