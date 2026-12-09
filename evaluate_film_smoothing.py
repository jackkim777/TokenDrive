"""Run paired, frame-logged Bench2Drive evaluations of temporal FiLM smoothing."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
from statistics import median
import subprocess
import sys
import time
from xml.etree import ElementTree

from tokendrive.ablation.film_smoothing_metrics import ABILITY_SCENARIOS, compute_ability, success

ROOT = Path(__file__).resolve().parent
BENCHMARK = Path(os.environ.get("BENCH2DRIVE_ROOT", ROOT / "Bench2Drive")).resolve()
CARLA = Path(os.environ.get("CARLA_ROOT", ROOT / "carla0915")).resolve()
CHECKPOINT = Path(os.environ.get("TOKENDRIVE_CHECKPOINT", ROOT / "pretrained/checkpoints/best.ckpt")).resolve()
OUTPUT = ROOT / "eval_output" / "film_smoothing"
AGENT = ROOT / "team_code/agent_token_drive_v3_temporal.py"
ROUTES = Path(os.environ.get("TOKENDRIVE_EVAL_ROUTES", BENCHMARK / "leaderboard/data/bench2drive_split")).resolve()
MANIFEST = ROOT / "docs/bench2drive/routes.csv"
FIELDS = ("acceleration", "angular_velocity", "forward_vector", "right_vector", "location", "rotation")
CRITERIA = ("longitudinal_acceleration", "lateral_acceleration", "magnitude_jerk",
            "longitudinal_jerk", "yaw_acceleration_as_scored", "yaw_rate")
GROUPS = {"longitudinal": (0, 3), "lateral_and_yaw": (1, 4, 5), "magnitude_jerk": (2,)}
BRAKE_THRESHOLD = 0.5
BRAKE_RESPONSE_WINDOW_S = 5
TECHNICAL_FAILURES = {
    "Started", "Failed", "Failed - Agent crashed", "Failed - Simulation crashed",
    "Failed - Agent couldn't be set up", "Failed - Agent's sensors were invalid",
    "Failed - TickRuntime",
}


def run_evaluator(evaluator_args):
    path = BENCHMARK / "leaderboard/leaderboard/leaderboard_evaluator.py"
    source = path.read_text()
    # Keep the evaluator's own-server cleanup and suppress its adapter-wide kill on failure.
    start = source.index('        if crashed:\n            cmd2 = "ps -ef')
    end = source.index("        return crashed", start)
    if "xargs -r kill -9" not in source[start:end]:
        raise RuntimeError("Unexpected evaluator cleanup code")
    sys.argv = [str(path), *evaluator_args]
    exec(compile(source[:start] + source[end:], str(path), "exec"),
         {"__name__": "__main__", "__file__": str(path)})


def evaluation_environment():
    simlingo = Path(os.environ.get("SIMLINGO_CODE_ROOT", BENCHMARK.parent)).resolve()
    weather_root = BENCHMARK
    if not (weather_root / "leaderboard/data/weather.xml").is_file():
        weather_root = simlingo
    if not (weather_root / "leaderboard/data/weather.xml").is_file():
        raise FileNotFoundError("Bench2Drive weather definitions are missing. Set SIMLINGO_CODE_ROOT.")
    python_version = f"{sys.version_info.major}.{sys.version_info.minor}"
    carla_eggs = (CARLA / "PythonAPI/carla/dist").glob(f"carla-*-py{python_version}-*.egg")
    local_paths = (
        str(ROOT), str(BENCHMARK / "leaderboard"), str(BENCHMARK / "scenario_runner"),
        str(CARLA / "PythonAPI/carla"),
        *(str(egg) for egg in sorted(carla_eggs)),
        str(simlingo), os.environ.get("PYTHONPATH"),
    )
    return {
        **os.environ,
        "CARLA_ROOT": str(CARLA),
        "WORK_DIR": str(weather_root),
        "SCENARIO_RUNNER_ROOT": str(BENCHMARK / "scenario_runner"),
        "LEADERBOARD_ROOT": str(BENCHMARK / "leaderboard"),
        "PYTHONPATH": os.pathsep.join(filter(None, local_paths)),
    }


def checkpoint_weights():
    if CHECKPOINT.is_file():
        return CHECKPOINT
    for relative in ("checkpoint/mp_rank_00_model_states.pt", "pytorch_model.bin"):
        weights = CHECKPOINT / relative
        if weights.is_file():
            return weights
    raise FileNotFoundError(f"Model weights not found in {CHECKPOINT}")


def load_record(path):
    result = json.loads(path.read_text())
    data = result["_checkpoint"]
    if data["progress"] != [1, 1] or len(data["records"]) != 1:
        raise ValueError(f"Incomplete route: {path}")
    record = data["records"][0]
    # The evaluator also uses bare "Failed" for ordinary driving failures.
    # A Finished entry with complete telemetry still contributes to the benchmark.
    finished_driving_failure = record["status"] == "Failed" and result.get("entry_status") == "Finished"
    if record["status"] in TECHNICAL_FAILURES and not finished_driving_failure:
        raise ValueError(f"Technical failure: {path}: {record['status']}")
    return record


def inputs():
    cases = {}
    with MANIFEST.open(newline="") as stream:
        for row in csv.DictReader(stream):
            route = ROUTES / row["split_xml"]
            if sha256(route.read_bytes()).hexdigest() != row["split_xml_sha256"]:
                raise ValueError(f"Route XML does not match the Bench2Drive manifest: {route}")
            cases[int(row["job_index"])] = route, f"RouteScenario_{row['route_id']}_rep0"
    return cases


def metric_path(directory, record):
    found = [p for p in directory.rglob("metric_info.json")
             if any(part.endswith(record["save_name"]) for part in p.parts)]
    if len(found) != 1:
        raise ValueError(f"Expected one trace for {record['save_name']}, found {len(found)}.")
    return found[0]


def completed_case(output, number, expected):
    case = output / f"route_{number:03}"
    record = load_record(case / "result.json")
    if record["route_id"] != expected:
        raise ValueError(f"Mismatched route: {case}")
    log = (case / "run.log").read_text(errors="replace")
    if ("Skipping scenario '" in log or "[ckpt] missing=0 unexpected=0" not in log
            or f"[ckpt] ckpt_file={checkpoint_weights()}" not in log):
        raise ValueError(f"Scenario or checkpoint setup did not pass: {case}")
    trace = metric_path(case, record)
    if len(json.loads(trace.read_text())) < 3:
        raise ValueError(f"Insufficient comfort telemetry: {trace}")
    frames = read_jsonl(case / "frames.jsonl")
    motion = json.loads(trace.read_text())
    scored = [row for row in frames if row["scored_frame"]]
    if [str(row["step"]) for row in scored] != list(motion):
        raise ValueError(f"Frame telemetry does not align with the official metric trace: {case}")
    if not (case / "events.jsonl").is_file():
        raise ValueError(f"Missing event telemetry: {case}")
    return record, trace


def read_jsonl(path):
    with path.open() as source:
        return [json.loads(line) for line in source]


def evaluate(route, evaluator_args):
    from leaderboard.scenarios.route_scenario import RouteScenario

    scenarios = {node.get("type") for node in ElementTree.parse(route).iter("scenario")}
    missing = scenarios.difference(RouteScenario.get_all_scenario_classes(None))
    if not scenarios or missing:
        raise ValueError(f"Scenario registration failed for {route}: {sorted(missing)}")
    with Path(os.environ["TEMPORAL_TOKEN_EVENTS"]).open("x", buffering=1) as log:
        install_event_logging(log, scenarios)
        run_evaluator(evaluator_args)


def install_event_logging(log, scenarios):
    from leaderboard.autoagents.agent_wrapper import AgentWrapper
    from leaderboard.scenarios.route_scenario import RouteScenario
    from srunner.scenarios.background_activity import BackgroundBehavior
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.scenarioatomics.atomic_behaviors import KeepVelocity, ScenarioTriggerer
    from srunner.scenariomanager.scenarioatomics.atomic_criteria import CollisionTest
    from srunner.scenariomanager.timer import GameTime
    from srunner.tools.background_manager import StopFrontVehicles

    original_trigger = ScenarioTriggerer.update
    original_signal = StopFrontVehicles.update
    original_stop = BackgroundBehavior._stop_road_front_vehicles
    original_collision = CollisionTest._count_collisions
    original_movement = KeepVelocity.initialise
    original_build = RouteScenario.build_scenarios
    original_call = AgentWrapper.__call__
    emergency = bool(scenarios.intersection(ABILITY_SCENARIOS["Emergency_Brake"]))
    active_scenarios = set()
    stopped_ids = set()
    route_scenario = None

    def emit(kind, frame=None, **values):
        row = {"kind": kind, "frame": GameTime.get_frame() if frame is None else frame,
               "simulation_time_s": GameTime.get_time(), "carla_elapsed_s": GameTime.get_carla_time(), **values}
        log.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")

    def trigger(actor):
        before = len(actor._triggered_scenarios)
        result = original_trigger(actor)
        for name in actor._triggered_scenarios[before:]:
            active_scenarios.add(name)
            emit("scenario_activation", scenario_key=name)
        return result

    def stop_signal(behavior):
        result = original_signal(behavior)
        emit("hard_break_stop_requested")
        return result

    def stop_vehicles(background):
        old = {actor.id for actor in background._scenario_stopped_actors}
        result = original_stop(background)
        world = CarlaDataProvider.get_world().get_snapshot()
        ego = world.find(background._ego_actor.id)
        actors = []
        if ego is not None:
            transform = ego.get_transform()
            forward = transform.get_forward_vector()
            ego_lane = background._map.get_waypoint(transform.location)
            for actor in background._scenario_stopped_actors:
                state = world.find(actor.id)
                if actor.id in old or state is None:
                    continue
                stopped_ids.add(actor.id)
                pos = state.get_transform().location
                delta = pos - transform.location
                lane = background._map.get_waypoint(pos)
                actors.append({"actor_id": actor.id, "ahead_m": delta.x * forward.x + delta.y * forward.y,
                               "same_road_lane": ego_lane is not None and lane is not None
                               and (lane.road_id, lane.lane_id) == (ego_lane.road_id, ego_lane.lane_id)})
        emit("hard_break_stop_applied", actors=actors)
        return result

    def collision(criterion, event):
        before = len(criterion.events)
        result = original_collision(criterion, event)
        if len(criterion.events) > before:
            emit("collision", frame=event.frame, event_elapsed_s=event.timestamp,
                 actor_id=event.other_actor.id)
        return result

    def crossing_movement(behavior):
        result = original_movement(behavior)
        parent_name = getattr(behavior.parent, "name", None)
        if emergency and (behavior.name == "AdversaryCrossing" or parent_name == "WalkerCrossing"):
            emit("crossing_motion_command", actor_id=behavior._actor.id,
                 actor_type=behavior._actor.type_id, behavior=behavior.name)
        return result

    def build(scenario, ego, debug=False):
        nonlocal route_scenario
        route_scenario = scenario
        return original_build(scenario, ego, debug=debug)

    def call(wrapper):
        control = original_call(wrapper)
        if not emergency or not active_scenarios:
            return control
        snapshot = CarlaDataProvider.get_world().get_snapshot()
        ids = set(stopped_ids)
        if route_scenario is not None:
            for scenario in tuple(route_scenario.list_scenarios):
                if scenario.config.route_var_name in active_scenarios:
                    ids.update(actor.id for actor in scenario.other_actors if actor is not None)
        states = []
        for actor_id in sorted(ids):
            state = snapshot.find(actor_id)
            if state is None:
                continue
            transform = state.get_transform()
            loc, vel, acc, forward = (transform.location, state.get_velocity(), state.get_acceleration(),
                                      transform.get_forward_vector())
            states.append({"actor_id": actor_id, "location": [loc.x, loc.y, loc.z],
                           "velocity": [vel.x, vel.y, vel.z], "acceleration": [acc.x, acc.y, acc.z],
                           "forward_vector": [forward.x, forward.y, forward.z]})
        if states:
            emit("scenario_actor_states", actors=states)
        return control

    ScenarioTriggerer.update = trigger
    StopFrontVehicles.update = stop_signal
    BackgroundBehavior._stop_road_front_vehicles = stop_vehicles
    CollisionTest._count_collisions = collision
    KeepVelocity.initialise = crossing_movement
    RouteScenario.build_scenarios = build
    AgentWrapper.__call__ = call


def tick_intervals(text):
    times = [float(value) for value in re.findall(r"System time = ([\d.]+)", text)]
    return [second - first for first, second in zip(times, times[1:])]


def run_route_process(command, env, log_path, log, probe=False):
    import psutil

    process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        started = time.monotonic()
        while process.poll() is None:
            with log_path.open("rb") as stream:
                stream.seek(max(0, log_path.stat().st_size - 8192))
                text = stream.read().decode(errors="replace")
            if "Signal 11 caught" in text or "Segmentation fault" in text:
                raise ValueError("CARLA crashed; evaluator stopped to release the GPU worker.")
            if probe:
                intervals = tick_intervals(text)
                if len(intervals) >= 10:
                    pace = median(intervals[-10:])
                    if pace > 3:
                        raise ValueError(f"Probe is too slow: median {pace:.2f} s/tick over 10 ticks.")
                if (time.time() - log_path.stat().st_mtime > 180
                        or (time.monotonic() - started > 360 and not intervals)):
                    raise ValueError("Probe stalled before producing regular simulation ticks.")
            time.sleep(2)
        return process.returncode
    finally:
        if process.poll() is None:
            try:
                descendants = psutil.Process(process.pid).children(recursive=True)
            except psutil.NoSuchProcess:
                descendants = []
            process.terminate()
            for child in descendants:
                try:
                    child.terminate()
                except psutil.NoSuchProcess:
                    pass
            _, remaining = psutil.wait_procs(descendants, timeout=5)
            for child in remaining:
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def run(args, mode):
    import torch

    if args.probe and (len(args.gpus) != 1 or len(args.routes or []) != 1):
        raise SystemExit("--probe requires one GPU and one route.")
    available = torch.cuda.device_count()
    if not available:
        raise SystemExit("CUDA is unavailable in this session. No CARLA evaluations were started.")
    if len(set(args.gpus)) != len(args.gpus) or any(g < 0 or g >= available for g in args.gpus):
        raise SystemExit(f"Select distinct GPU indices in 0..{available - 1}.")
    if not (CARLA / "CarlaUE4.sh").is_file():
        raise SystemExit(f"CARLA launcher not found under {CARLA}. Set CARLA_ROOT.")
    try:
        checkpoint_weights()
        base_env = evaluation_environment()
        cases = inputs()
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    selected = sorted(set(args.routes)) if args.routes else sorted(cases)
    if invalid := set(selected).difference(cases):
        raise SystemExit(f"Unknown route indices: {sorted(invalid)}")
    output = args.output / mode
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = output / "settings.json"
        config = {"mode": mode, "alpha": args.alpha if mode == "on" else None,
                  "checkpoint": str(CHECKPOINT), "traffic_manager_seed": 1}
        if settings.exists():
            if json.loads(settings.read_text()) != config:
                raise SystemExit(f"Existing settings differ in {output}. Use a separate output directory.")
        else:
            settings.write_text(json.dumps(config, indent=2) + "\n")
        pending = Queue()
        for number in selected:
            case = output / f"route_{number:03}"
            if not case.exists():
                pending.put((number, *cases[number]))
        print(f"Seed 1 {mode}: {pending.qsize()}/{len(selected)} selected routes unattempted.", flush=True)

        def worker(gpu):
            while True:
                try:
                    number, route, expected = pending.get_nowait()
                except Empty:
                    return
                case = output / f"route_{number:03}"
                try:
                    case.mkdir()
                except FileExistsError:
                    continue
                env = base_env.copy()
                env.pop("ROUTES", None)
                env.update(CUDA_VISIBLE_DEVICES=str(gpu), SAVE_PATH=str(case / "viz"),
                           TEMPORAL_FILM_MODE=mode, TEMPORAL_FILM_ALPHA=str(args.alpha),
                           TEMPORAL_TOKEN_FRAMES=str(case / "frames.jsonl"),
                           TEMPORAL_TOKEN_EVENTS=str(case / "events.jsonl"))
                command = [
                    sys.executable, "-u", str(Path(__file__).resolve()), "_evaluate", str(route),
                    f"--routes={route}", "--repetitions=1", "--track=SENSORS", "--timeout=600",
                    f"--checkpoint={case / 'result.json'}", f"--debug-checkpoint={case / 'live.txt'}",
                    f"--agent={AGENT}", f"--agent-config={CHECKPOINT}",
                    "--traffic-manager-seed=1", "--host=127.0.0.1",
                    f"--port={21000 + gpu * 100}", f"--traffic-manager-port={31000 + gpu * 100}",
                    f"--gpu-rank={gpu}",
                ]
                print(f"GPU {gpu} | route {number:03} | starting | {case / 'run.log'}", flush=True)
                log_path = case / "run.log"
                try:
                    with log_path.open("x") as log:
                        returncode = run_route_process(command, env, log_path, log, probe=args.probe)
                    if returncode:
                        raise ValueError(f"Evaluator exit status {returncode}")
                    record, _ = completed_case(output, number, expected)
                    intervals = tick_intervals(log_path.read_text(errors="replace"))
                    pace = f" | median {median(intervals):.3f} s/tick" if intervals else ""
                    print(f"GPU {gpu} | route {number:03} | {record['status']}{pace}", flush=True)
                except (OSError, ValueError, KeyError) as exc:
                    print(f"GPU {gpu} | route {number:03} | incomplete: {exc} | {case / 'run.log'}",
                          file=sys.stderr, flush=True)

        with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
            list(pool.map(worker, args.gpus))
        complete = valid_cases(output, {number: cases[number] for number in selected})
        print(f"Seed 1 {mode}: {len(complete)}/{len(selected)} selected routes complete.", flush=True)
        return len(complete) == len(selected)


def comfort_trace(path):
    import numpy as np
    # Load the pinned Bench2Drive metric from the selected benchmark checkout.
    path_to_metric = BENCHMARK / "tools/efficiency_smoothness_benchmark.py"
    spec = spec_from_file_location("bench2drive_comfort", path_to_metric)
    metric = module_from_spec(spec)
    spec.loader.exec_module(metric)

    rows = json.loads(path.read_text()).values()
    arrays = {key: np.asarray([row[key] for row in rows]) for key in FIELDS}
    length = len(arrays["acceleration"])
    if length < 3:
        raise ValueError(f"Insufficient comfort telemetry: {path}")
    windows = [slice(0, length)] if length <= 20 else [
        slice(i, i + 20) for i in range(0, length - 19, 20)
    ]
    checks = np.array([
        metric.compute_comfort_metric(**{key: arr[window] for key, arr in arrays.items()}, return_checks=True)
        for window in windows
    ])
    score = float(np.all(checks, axis=1).mean())
    if score != metric.seg_compute_comfort_metric(**arrays):
        raise AssertionError(f"Comfortness mismatch for {path}")
    return score, checks


def score_rows(pairs):
    import numpy as np

    records, per_route, efficiency, groups = [], {}, [], defaultdict(list)
    for number, (record, trace) in pairs.items():
        records.append(record)
        score, checks = comfort_trace(trace)
        per_route[number] = {
            "route_id": record["route_id"], "scenario": record["scenario_name"],
            "success": success(record), "driving_score": record["scores"]["score_composed"],
            "comfortness": 100 * score, "windows": len(checks),
            "violation_counts": dict(zip(CRITERIA, (~checks).sum(axis=0).tolist())),
        }
        values = []
        for message in record["infractions"]["min_speed_infractions"]:
            value = float(re.search(r"\b(\d+\.?\d*)%", message)[1])
            if value <= 1000:
                values.append(value)
        if values:
            efficiency.append(float(np.mean(values)))
        for key, ids in GROUPS.items():
            remaining = [i for i in range(len(CRITERIA)) if i not in ids]
            fail = ~np.all(checks[:, ids], axis=1)
            others_pass = np.all(checks[:, remaining], axis=1)
            groups[key].append((int(fail.sum()), int((fail & others_pass).sum()), len(checks)))
    count = len(records)
    n_windows = sum(row["windows"] for row in per_route.values())
    ability = compute_ability(records)
    return {
        "routes": count,
        "driving_score": float(np.mean([r["scores"]["score_composed"] for r in records])),
        "route_completion_pct": float(np.mean([r["scores"]["score_route"] for r in records])),
        "success_rate_pct": 100 * sum(map(success, records)) / count,
        "successful_routes": sum(map(success, records)),
        "efficiency": float(np.mean(efficiency)) if efficiency else None,
        "comfortness": float(np.mean([row["comfortness"] for row in per_route.values()])),
        "ability_pct": {key: 100 * value for key, value in ability.items()},
        "infraction_counts": {
            key: sum(len(record["infractions"].get(key, [])) for record in records)
            for key in records[0]["infractions"]
        },
        "windows": n_windows,
        "criterion_violation_pct_of_windows": {
            key: 100 * sum(row["violation_counts"][key] for row in per_route.values()) / n_windows
            for key in CRITERIA
        },
        "group_violation_pct_of_windows": {
            key: 100 * sum(failed for failed, _, _ in values) / n_windows
            for key, values in groups.items()
        },
        "comfortness_pp_lost_to_group_alone": {
            key: 100 * float(np.mean([exclusive / total for _, exclusive, total in values]))
            for key, values in groups.items()
        },
        "per_route": per_route,
    }



def valid_cases(directory, cases):
    valid = {}
    for number, (_, expected) in cases.items():
        try:
            valid[number] = completed_case(directory, number, expected)
        except (OSError, ValueError, KeyError):
            continue
    return valid


def transition_summary(pairs, directory):
    import numpy as np
    from scipy.stats import spearmanr

    rows = []
    other_transitions = []
    brake_events = []
    for number, (record, trace) in pairs.items():
        case = directory / f"route_{number:03}"
        all_frames = read_jsonl(case / "frames.jsonl")
        frames = [row for row in all_frames if row["scored_frame"]]
        _, checks = comfort_trace(trace)
        for i, criteria in enumerate(checks):
            window = frames[20 * i:20 * (i + 1)]
            adjacent = [(a, b) for a, b in zip(window, window[1:])
                        if b["frame"] == a["frame"] + 1 and a["tokens"] and b["tokens"]]
            if not adjacent:
                continue
            switches, distribution_change = {}, {}
            for head in adjacent[0][0]["tokens"]:
                switches[head] = float(np.mean([
                    a["tokens"][head]["argmax"] != b["tokens"][head]["argmax"] for a, b in adjacent
                ]))
                distribution_change[head] = float(np.mean([
                    0.5 * np.abs(np.asarray(a["tokens"][head]["probabilities"])
                                 - b["tokens"][head]["probabilities"]).sum() for a, b in adjacent
                ]))
            rows.append({"route_index": number, "first_frame": window[0]["frame"],
                         "last_frame": window[-1]["frame"], "adjacent_pairs": len(adjacent),
                         "switch_rate": switches, "distribution_total_variation": distribution_change,
                         "violations": dict(zip(CRITERIA, (~criteria).tolist()))})
        for i, (before, row) in enumerate(zip(frames, frames[1:]), 1):
            if row["frame"] != before["frame"] + 1 or not before["tokens"] or not row["tokens"]:
                continue
            for head in ("lateral_action", "longitudinal_action"):
                if before["tokens"][head]["label"] == "other" or row["tokens"][head]["label"] != "other":
                    continue
                other_transitions.append({
                    "route_index": number, "frame": row["frame"], "head": head,
                    "from": before["tokens"][head]["label"], "previous_control": before["control"],
                    "next_20_ticks": [{"frame": r["frame"], "control": r["control"],
                                       "speed_mps": r["motion"]["speed_mps"],
                                       "rotation": r["motion"]["rotation"], "location": r["motion"]["location"]}
                                      for r in frames[i:i + 20]],
                })
        events = read_jsonl(case / "events.jsonl")
        braking = braking_summary(number, all_frames, events)
        if not braking and record["scenario_name"].rsplit("_", 1)[0] in ABILITY_SCENARIOS["Emergency_Brake"]:
            braking = [{"route_index": number, "status": "no_supported_hazard_anchor",
                        "scenario_activations": [event for event in events if event["kind"] == "scenario_activation"]}]
        brake_events.extend(braking)

    correlations = {}
    if rows:
        for head in rows[0]["switch_rate"]:
            x = np.asarray([row["switch_rate"][head] for row in rows])
            tv = np.asarray([row["distribution_total_variation"][head] for row in rows])
            switched = x > 0
            def rho(a, b):
                return float(spearmanr(a, b).statistic) if np.ptp(a) and np.ptp(b) else None
            correlations[head] = {
                "mean_window_switch_rate": float(x.mean()),
                "pooled_frame_pair_switch_rate": float(np.average(x, weights=[row["adjacent_pairs"] for row in rows])),
                "windows_with_switch": int(switched.sum()),
                "windows_without_switch": int((~switched).sum()),
                "by_criterion": {},
            }
            for criterion in CRITERIA:
                y = np.asarray([row["violations"][criterion] for row in rows], dtype=int)
                correlations[head]["by_criterion"][criterion] = {
                    "spearman_switch_rate": rho(x, y),
                    "spearman_distribution_change": rho(tv, y),
                    "violation_rate_with_switch": float(y[switched].mean()) if switched.any() else None,
                    "violation_rate_without_switch": float(y[~switched].mean()) if (~switched).any() else None,
                }
    return {"windows": len(rows), "correlations": correlations, "other_transitions": other_transitions,
            "hard_brake_events": brake_events}, rows


def braking_summary(number, frames, events):
    results = []
    for event in events:
        if event["kind"] not in ("hard_break_stop_applied", "crossing_motion_command"):
            continue
        candidates = [actor for actor in event.get("actors", ()) if actor["same_road_lane"] and actor["ahead_m"] > 0]
        lead = min(candidates, key=lambda actor: actor["ahead_m"]) if candidates else None
        eligible = lead is not None or event["kind"] == "crossing_motion_command"
        collision = min((r for r in events if r["kind"] == "collision" and r["frame"] > event["frame"]),
                        key=lambda r: r["frame"], default=None)
        # The scenario tree is ticked after the ego command on the event frame.
        past = [row for row in frames if row["frame"] <= event["frame"]]
        later = [row for row in frames if row["frame"] > event["frame"]
                 and row["simulation_time_s"] <= event["simulation_time_s"] + BRAKE_RESPONSE_WINDOW_S
                 and (collision is None or row["frame"] < collision["frame"])]
        braking = next((row for row in later if row["control"]["brake"] >= BRAKE_THRESHOLD), None)
        already = past[-1]["control"]["brake"] >= BRAKE_THRESHOLD if past else None
        results.append({"route_index": number, "event": event, "lead": lead,
                        "status": "command_anchor_available" if eligible else "no_same_lane_lead",
                        "collision_frame": collision["frame"] if collision else None,
                        "brake_already_active": already,
                        "brake_command_frame": braking["frame"] if braking and already is False and eligible else None,
                        "command_latency_s": braking["simulation_time_s"] - event["simulation_time_s"]
                        if braking and already is False and eligible else None})
    return results


def summarize(output, selected=None):
    cases = {number: case for number, case in inputs().items() if selected is None or number in selected}
    pairs = {mode: valid_cases(output / mode, cases) for mode in ("off", "on")}
    common = sorted(pairs["off"].keys() & pairs["on"].keys())
    for number in common:
        off, on = (pairs[mode][number][0] for mode in ("off", "on"))
        if any(off[key] != on[key] for key in ("scenario_name", "weather_id")):
            raise ValueError(f"OFF and ON differ in scenario or weather for route {number:03}")
    if not common:
        print("No completed OFF/ON pair yet.", file=sys.stderr)
        return
    report = {"traffic_manager_seed": 1, "comparison": "Same valid route IDs in OFF and ON.",
              "requested_routes": len(cases), "matched_routes": common,
              "unavailable_routes": {mode: sorted(cases.keys() - valid.keys()) for mode, valid in pairs.items()},
              "statistics": "Window-level descriptive Spearman correlations; no causal inference or p-values.",
              "brake_response": {"brake_threshold": BRAKE_THRESHOLD, "window_s": BRAKE_RESPONSE_WINDOW_S,
                                 "clock_origin": "Scenario-side stop/crossing command, not physical hazard onset."}}
    for mode, valid in pairs.items():
        matched = {number: valid[number] for number in common}
        mode_dir = output / mode
        telemetry, window_rows = transition_summary(matched, mode_dir)
        with (mode_dir / "comfort_windows.jsonl").open("w") as stream:
            for row in window_rows:
                stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        report[mode] = {"scores": score_rows(matched), **telemetry}
    report["on_minus_off"] = {key: report["on"]["scores"][key] - report["off"]["scores"][key]
                              for key in ("driving_score", "success_rate_pct", "comfortness")}
    path = output / "comparison.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Paired routes: {len(common)}/{len(cases)} | {report['on_minus_off']} | {path}")


def main():
    if sys.argv[1:2] == ["_evaluate"]:
        evaluate(Path(sys.argv[2]), sys.argv[3:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "summarize"])
    parser.add_argument("--mode", choices=["off", "on", "both"], default="both")
    parser.add_argument("--alpha", type=float, default=0.5, help="EMA weight on the current frame.")
    parser.add_argument("--output", type=lambda value: Path(value).resolve(), default=OUTPUT)
    parser.add_argument("--gpus", type=int, nargs="+", default=list(range(8)),
                        help="GPU indices to use (default: 0 through 7).")
    parser.add_argument("--routes", type=int, nargs="+", help="Use the same route-file indices in both conditions.")
    parser.add_argument("--probe", action="store_true", help="Guard a single route on one GPU against stalls.")
    args = parser.parse_args()
    if not 0 < args.alpha <= 1:
        parser.error("--alpha must be in (0, 1].")
    if args.command == "summarize":
        summarize(args.output, args.routes)
        return
    modes = ("off", "on") if args.mode == "both" else (args.mode,)
    complete = [run(args, mode) for mode in modes]
    if args.mode == "both" and all((args.output / mode / "settings.json").is_file()
                                  for mode in ("off", "on")):
        summarize(args.output, args.routes)
    if not all(complete):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
