# Bench2Drive evaluation version

[Training and evaluation guide](../USAGE.md#4-closed-loop-evaluation) · [V3 token-masking protocol](../../tokendrive/ablation/README.md#table-4-closed-loop-token-masking-with-tokendrive-v3)

| Component | Version or setting |
| --- | --- |
| Simulator | CARLA 0.9.15 |
| Leaderboard and ScenarioRunner | Bench2Drive directories bundled with [SimLingo commit `743b243afd6cf5ff51b9fa1f8cac86f22d569684`](https://github.com/RenzKa/simlingo/tree/743b243afd6cf5ff51b9fa1f8cac86f22d569684/Bench2Drive), with the [evaluator port patch](evaluator-port.patch) |
| Route source | [`leaderboard/data/bench2drive220.xml` at Bench2Drive tag `0.0.4`](https://github.com/Thinklab-SJTU/Bench2Drive/blob/0.0.4/leaderboard/data/bench2drive220.xml) |
| Original route split | [220 single-route XML files in the SimLingo checkout](https://github.com/RenzKa/simlingo/tree/743b243afd6cf5ff51b9fa1f8cac86f22d569684/leaderboard/data/bench2drive_split), in the order listed in [`routes.csv`](routes.csv) |
| Evaluator arguments | `--track=SENSORS --repetitions=1 --timeout=600` |
| Checkpoint | [TokenDrive V3 inference release](https://huggingface.co/Yunseong6/TokenDrive/tree/a82d6c2b82a185ddc70a53b2f729b519203e2158), training seed 42, epoch index 19, 64 route waypoints |
| Traffic Manager seeds | 1, 2, and 3 for the reported V3 evaluation. The matched V3 token-masking protocol uses seed 1 for each variant. |

The route manifest records the split filename, original route ID, CARLA town, scenario type, and SHA-256 of each XML. The SHA-256 of the upstream combined XML is `ffff24b3a2b8584632730fb42de7cb6036af780c3952cfef08ee8cf96a712f88`. The Bench2Drive tag also contains `bench2drive_0.0.4_val.xml`, which defines a different route set.

## Prepare the evaluator and routes

From the TokenDrive root, use a dedicated SimLingo checkout for these files.

```bash
git clone https://github.com/RenzKa/simlingo.git ../simlingo-bench2drive
export TOKENDRIVE_REPO_ROOT="$PWD"
export SIMLINGO_CODE_ROOT="$(cd ../simlingo-bench2drive && pwd)"
git -C "$SIMLINGO_CODE_ROOT" checkout --detach 743b243afd6cf5ff51b9fa1f8cac86f22d569684
git -C "$SIMLINGO_CODE_ROOT" apply "$TOKENDRIVE_REPO_ROOT/docs/bench2drive/evaluator-port.patch"

export BENCH2DRIVE_ROOT="$SIMLINGO_CODE_ROOT/Bench2Drive"
export TOKENDRIVE_EVAL_ROUTES="$SIMLINGO_CODE_ROOT/leaderboard/data/bench2drive_split"
awk -F, 'NR > 1 { print $6 "  " $2 }' docs/bench2drive/routes.csv |
    (cd "$TOKENDRIVE_EVAL_ROUTES" && sha256sum -c -)
```

The [usage guide](../USAGE.md#4-closed-loop-evaluation) covers CARLA, SLURM, and checkpoint setup. Use the [V3 masking commands](../../tokendrive/ablation/README.md#table-4-closed-loop-token-masking-with-tokendrive-v3) to evaluate all three variants with the same checkpoint and route files.

## Temporal FiLM smoothing

Use the evaluator and routes above with the released V3 checkpoint. Apply the
[comfort metric patch](film-comfort.patch) once to expose the six individual
comfort checks used in the comparison.

```bash
git -C "$SIMLINGO_CODE_ROOT" apply --unidiff-zero "$TOKENDRIVE_REPO_ROOT/docs/bench2drive/film-comfort.patch"
python evaluate_film_smoothing.py run --mode on --gpus 0
```

In ON mode, the agent applies an exponential moving average to the FiLM scale
and bias in the full conditioning pass. The default weight on the current frame
is 0.5, and the average starts fresh for every route. OFF mode uses the same
checkpoint and instrumentation with smoothing disabled. Both use Traffic Manager
seed 1. Use `--routes` to select route indices from the manifest.

The runner stores each mode and route under `eval_output/film_smoothing/` by
default. The summary uses completed routes present in both modes.

```bash
python evaluate_film_smoothing.py run --mode off --gpus 0
python evaluate_film_smoothing.py summarize
```
