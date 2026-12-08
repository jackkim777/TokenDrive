"""Bench2Drive evaluation launcher.

Portions adapted from SimLingo evaluation scripts (Apache-2.0) and modified
for TokenDrive.
"""
# %%
import argparse
import os
import shlex
import subprocess
import time
import ujson
import shutil
from tqdm.autonotebook import tqdm

# %%
def get_num_jobs(job_name, username):
    len_usrn = len(username)
    num_running_jobs = int(
        subprocess.check_output(
            f"SQUEUE_FORMAT2='username:{len_usrn},name:130' squeue --sort V | grep {username} | grep {job_name} | wc -l",
            shell=True,
        ).decode('utf-8').replace('\n', ''))
    try:
        with open('max_num_jobs.txt', 'r', encoding='utf-8') as f:
            max_num_parallel_jobs = int(f.read())
    except:
        max_num_parallel_jobs = 1

    return num_running_jobs, max_num_parallel_jobs

# %%
def bash_file_bench2drive(job, port, tm_port, partition_name):
    cfg = job["cfg"]
    route = job["route"]
    route_id = job["route_id"]
    seed = job["seed"]
    viz_path = job["viz_path"]
    result_file = job["result_file"]
    log_file = job["log_file"]
    err_file = job["err_file"]
    job_file = job["job_file"]

    # Assign GPU ID from port offset (cycles 0-7) so concurrent jobs each use a distinct GPU
    gpu_id = (port - 10000) // 50 % 8

    table4_env = 'unset TOKENDRIVE_TABLE4_VARIANT'
    if cfg['table4_variant']:
        table4_env = f'export TOKENDRIVE_TABLE4_VARIANT={cfg["table4_variant"]}'

    with open(job_file, 'w', encoding='utf-8') as rsh:
            rsh.write(f'''#!/bin/bash
#SBATCH --job-name={cfg["agent"]}_{seed}_{cfg["benchmark"]}_{route_id}
#SBATCH --partition={partition_name}
#SBATCH -o {log_file}
#SBATCH -e {err_file}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40gb
#SBATCH --time=3-00:00
#SBATCH --gres=gpu:1

echo JOB ID $SLURM_JOB_ID

# Avoid sourcing .bashrc to prevent environment conflicts
# source ~/.bashrc

__conda_setup="$(conda 'shell.bash' 'hook' 2> /dev/null)"
if [ $? -eq 0 ]; then eval "$__conda_setup"; fi
unset __conda_setup
conda activate {shlex.quote(cfg["conda_env"])}
cd {shlex.quote(cfg["repo_root"])}

# --- Explicit GPU assignment (port-based) ---
export CUDA_VISIBLE_DEVICES={gpu_id}

# --- set roots ---
export CARLA_ROOT={shlex.quote(cfg["carla_root"])}
export WORK_DIR={shlex.quote(cfg["bench2drive_root"])}
export SCENARIO_RUNNER_ROOT=$WORK_DIR/scenario_runner
export LEADERBOARD_ROOT=$WORK_DIR/leaderboard

# --- reset & set PYTHONPATH (avoid conflicts) ---
export PYTHONPATH=""
export PYTHONPATH=$CARLA_ROOT/PythonAPI/carla
export PYTHONPATH=$PYTHONPATH:$CARLA_ROOT/PythonAPI/carla/dist/carla-0.9.15-py3.7-linux-x86_64.egg
export PYTHONPATH=$PYTHONPATH:$LEADERBOARD_ROOT
export PYTHONPATH=$PYTHONPATH:$SCENARIO_RUNNER_ROOT
export PYTHONPATH=$PYTHONPATH:{cfg["repo_root"]}
if [ -n "$SIMLINGO_CODE_ROOT" ]; then
    export PYTHONPATH="$PYTHONPATH:$SIMLINGO_CODE_ROOT"
fi

export SAVE_PATH={viz_path}
{table4_env}

python -u $LEADERBOARD_ROOT/leaderboard/leaderboard_evaluator.py --routes={route} \
  --repetitions=1 \
  --track=SENSORS \
  --checkpoint={result_file} \
  --timeout=600 \
  --agent={cfg["agent_file"]} \
  --agent-config={cfg["checkpoint"]} \
  --traffic-manager-seed={seed} \
  --host=127.0.0.1 \
  --port={port} \
  --traffic-manager-port={tm_port} \
  --gpu-rank={gpu_id}
''')


# %%
def get_running_jobs():
    user = os.environ.get("USER", "")
    cmd = f'squeue -u {user}'
    running_jobs = subprocess.check_output(cmd, shell=True).decode("utf-8").splitlines()
    running_jobs = set(x.strip().split()[0] for x in running_jobs[1:])  # skip header line
    return running_jobs


# %%
def has_complete_result(result_file):
    retry_statuses = {
        "Failed - Agent couldn't be set up", "Failed", "Failed - Simulation crashed", "Failed - Agent crashed",
    }
    try:
        with open(result_file, 'r', encoding='utf-8') as file:
            checkpoint = ujson.load(file)['_checkpoint']
        progress = checkpoint['progress']
        records = checkpoint['records']
        return len(progress) >= 2 and progress[0] >= progress[1] and len(records) == 1 and (
            records[0]['status'] not in retry_statuses
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def filter_completed(jobs):
    filtered_jobs = []

    running_jobs = get_running_jobs()
    for job in jobs:

        # If job is running we keep it in list (other function does killing)
        if "job_id" in job:
           if job["job_id"] in running_jobs:
              filtered_jobs.append(job)
              continue

        if job['cfg']['table4_variant']:
            if job['tries'] > 0 and not has_complete_result(job['result_file']):
                filtered_jobs.append(job)
            continue

        # Keep failed jobs to resubmit
        result_file = job["result_file"]
        if os.path.exists(result_file):
            try:
                with open(result_file, "r") as f:
                    evaluation_data = ujson.load(f)
            except:
                if job["tries"] > 0:
                    filtered_jobs.append(job)
                    continue


            progress = evaluation_data['_checkpoint']['progress']

            need_to_resubmit = False
            if len(progress) < 2 or progress[0] < progress[1]:
                need_to_resubmit = True
            else:
                for record in evaluation_data['_checkpoint']['records']:
                    if record['status'] == 'Failed - Agent couldn\'t be set up':
                        need_to_resubmit = True
                    elif record['status'] == 'Failed':
                        need_to_resubmit = True
                    elif record['status'] == 'Failed - Simulation crashed':
                        need_to_resubmit = True
                    elif record['status'] == 'Failed - Agent crashed':
                        need_to_resubmit = True

            if need_to_resubmit and job["tries"] > 0:
                filtered_jobs.append(job)
        # Results file doesnt exist
        elif job["tries"] > 0:
            filtered_jobs.append(job)
    return filtered_jobs

# %%
def kill_dead_jobs(jobs):

    running_jobs = get_running_jobs()

    for job in jobs:

        if "job_id" in job:
            job_id = job["job_id"]

        elif os.path.exists(job["log_file"]):
            with open(job["log_file"], "r") as f:
                job_id = f.readline().strip().replace("JOB ID ", "")

        else:
            continue

        if job_id not in running_jobs:
            continue

        log = job["log_file"]
        if not os.path.exists(job["log_file"]):
            continue

        with open(log) as f:
            lines = f.readlines()
        if len(lines)==0:
            continue

        # TODO this needs to be improved, maybe also consider the err file?
        if any(["Watchdog exception" in line for line in lines]) or \
            "Engine crash handling finished; re-raising signal 11 for the default handler. Good bye.\n" in lines or \
            "[91mStopping the route, the agent has crashed:\n" in lines:

            subprocess.Popen(f"scancel {job_id}", shell=True)

# ============================================================
# USER CONFIG — set these to match your environment
# ============================================================
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--table4", action="store_true", help="Evaluate all three token masks with one V3 checkpoint and Traffic Manager seed 1.")
parser.add_argument("--dry-run", action="store_true", help="Write and count the job scripts without submitting them.")
args = parser.parse_args()

REPO_ROOT   = os.path.abspath(os.environ.get("TOKENDRIVE_REPO_ROOT", os.getcwd()))
CARLA_ROOT  = os.environ.get("CARLA_ROOT", "carla0915")
CHECKPOINT  = os.environ.get("TOKENDRIVE_CHECKPOINT", f"{REPO_ROOT}/pretrained/checkpoints/best.ckpt")
OUT_ROOT    = os.path.abspath(os.environ.get("TOKENDRIVE_EVAL_OUTPUT", "eval_output_table4" if args.table4 else "eval_output"))
BENCH2DRIVE_ROOT = os.path.abspath(os.environ.get("BENCH2DRIVE_ROOT", f"{REPO_ROOT}/Bench2Drive"))
ROUTE_PATH  = os.environ.get("TOKENDRIVE_EVAL_ROUTES", f"{BENCH2DRIVE_ROOT}/leaderboard/data/bench2drive_split")
AGENT_FILE  = f"{REPO_ROOT}/team_code/agent_token_drive_v3.py"
USERNAME    = os.environ.get("USER", "user")
# ============================================================

if args.table4:
    CHECKPOINT = os.path.abspath(os.path.join(REPO_ROOT, CHECKPOINT))
    if os.path.isdir(CHECKPOINT):
        weight_files = ("checkpoint/mp_rank_00_model_states.pt", "pytorch_model.bin")
        has_weights = any(os.path.isfile(os.path.join(CHECKPOINT, path)) for path in weight_files)
    else:
        has_weights = os.path.isfile(CHECKPOINT)
    checkpoint_config = os.path.join(os.path.dirname(os.path.dirname(CHECKPOINT)), ".hydra", "config.yaml")
    if not has_weights or not os.path.isfile(checkpoint_config):
        parser.error(f"Set TOKENDRIVE_CHECKPOINT to the downloaded V3 checkpoint with its Hydra config: {CHECKPOINT}")

variants = ("full", "mask_action", "mask_context_action") if args.table4 else (None,)
configs = [
    {
    "agent": f"tokendrive_v3_{variant}" if variant else "tokendrive_v3",
    "checkpoint": CHECKPOINT,
    "benchmark": "bench2drive",
    "route_path": ROUTE_PATH,
    "seeds": [1] if args.table4 else [1, 2, 3],
    "tries": 2,
    "out_root": OUT_ROOT,
    "carla_root": CARLA_ROOT,
    "repo_root": REPO_ROOT,
    "bench2drive_root": BENCH2DRIVE_ROOT,
    "agent_file": AGENT_FILE,
    "table4_variant": variant,
    "conda_env": os.environ.get("TOKENDRIVE_EVAL_CONDA_ENV", "tokendrive"),
    "team_code": "team_code",
    "agent_config": "not_used",
    "username": USERNAME
    }
    for variant in variants
]


# %%
job_queue = []
for cfg_idx, cfg in enumerate(configs):
    route_path = cfg["route_path"]
    # routes = [x for x in os.listdir(route_path) if x[-4:]==".xml"] #########################################

    if cfg["benchmark"] == "bench2drive":
        fill_zeros = 3
    else:
        fill_zeros = 2
    routes = sorted(x for x in os.listdir(route_path) if x.endswith(".xml"))
    if not routes:
        parser.error(f"No route XML files found in {route_path}")

    for seed in cfg["seeds"]:
        seed = str(seed)

        base_dir = os.path.join(cfg["out_root"], cfg["agent"], cfg["benchmark"], seed)
        os.makedirs(os.path.join(base_dir, "run"), exist_ok=True)
        os.makedirs(os.path.join(base_dir, "res"), exist_ok=True)
        os.makedirs(os.path.join(base_dir, "out"), exist_ok=True)
        os.makedirs(os.path.join(base_dir, "err"), exist_ok=True)

        for route in routes:
            route_id = route.split("_")[-1][:-4].zfill(fill_zeros)
            route = os.path.abspath(os.path.join(route_path, route))

            viz_path = os.path.join(base_dir, "viz", route_id)
            os.makedirs(viz_path, exist_ok=True)

            result_file = os.path.join(base_dir, "res", f"{route_id}_res.json")
            log_file = os.path.join(base_dir, "out", f"{route_id}_out.log")
            err_file = os.path.join(base_dir, "err", f"{route_id}_err.log")

            job_file = os.path.join(base_dir, "run", f'eval_{route_id}.sh')

            job = {
                "cfg": cfg,
                "route": route,
                "route_id": route_id,
                "seed": seed,
                "viz_path": viz_path,
                "result_file": result_file,
                "log_file": log_file,
                "err_file": err_file,
                "job_file": job_file,
                "tries": cfg["tries"]
            }

            job_queue.append(job)

# %%
carla_world_ports = set(range(10000, 20000, 50))
carla_streaming_ports = set(range(20000, 30000, 50))
carla_tm_ports = set(range(30000, 40000, 50))

# %%
jobs = len(job_queue)
partition_name = "main"
if args.dry_run:
    for job in job_queue:
        bash_file_bench2drive(job, 10000, 30000, partition_name)
    print(f"Wrote {jobs} job scripts to {OUT_ROOT}")
    raise SystemExit(0)

progress = tqdm(total=jobs)
table4_jobs = job_queue if args.table4 else []
while job_queue:
    kill_dead_jobs(job_queue)
    job_queue = filter_completed(job_queue)

    progress.update(jobs - len(job_queue) - progress.n)
    if not job_queue:
        break

    running_jobs = get_running_jobs()

    used_ports = set()
    for job in job_queue:
        if "job_id" in job and job["job_id"] in running_jobs:
            used_ports.update(job["ports"])

    try:
        with open('max_num_jobs.txt', 'r', encoding='utf-8') as f:
            max_num_parallel_jobs = int(f.read())
    except FileNotFoundError:
        max_num_parallel_jobs = 1

    if len(running_jobs) >= max_num_parallel_jobs:
        time.sleep(5)
        continue

    for job in job_queue:
        if job["tries"] <= 0:
            continue

        if "job_id" in job and job["job_id"] in running_jobs: # Das funktioniert nicht wenn man neu startet...
            continue

        if os.path.exists(job["log_file"]):
            with open(job["log_file"], "r") as f:
                job_id = f.readline().strip().replace("JOB ID ", "")
                if job_id in running_jobs:
                    print(f"{job['log_file']} already started.")
                    continue

        # Need to submit this job
        # Make bash file:
        carla_world_port_start = next(iter(carla_world_ports.difference(used_ports)))
        carla_streaming_port_start = next(iter(carla_streaming_ports.difference(used_ports)))
        carla_tm_port_start = next(iter(carla_tm_ports.difference(used_ports)))

        if job["cfg"]["benchmark"].lower() == "bench2drive":
            bash_file_bench2drive(job, carla_world_port_start, carla_tm_port_start, partition_name)
            job["ports"] = {carla_world_port_start, carla_tm_port_start}
        else:
            raise NotImplementedError(f"Benchmark {job['cfg']['benchmark']} not implemented.")

        # submit
        shutil.rmtree(job["viz_path"])
        os.mkdir(job["viz_path"])
        job_id = subprocess.check_output(f'sbatch {job["job_file"]}', shell=True).decode('utf-8').strip().rsplit(' ', maxsplit=1)[-1]

        job["job_id"] = job_id
        job["tries"] -= 1

        print(f'submit {job["job_file"]}')
        print(len(job_queue))
        break

    time.sleep(10)

incomplete = [job['result_file'] for job in table4_jobs if not has_complete_result(job['result_file'])]
if incomplete:
    for result_file in incomplete:
        print(f"Incomplete Table 4 result: {result_file}")
    raise SystemExit(f"{len(incomplete)} Table 4 jobs ended without a complete route result")
