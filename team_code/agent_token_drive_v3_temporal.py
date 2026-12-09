"""V3 benchmark agent with per-frame telemetry and optional temporal FiLM EMA."""

import json
import os
from pathlib import Path

import torch
from srunner.scenariomanager.timer import GameTime

from team_code.agent_token_drive_v3 import TokenDriveAgent
from tokendrive.dataloader.dataset import (
    ROUTE_ACTION_MAP, ROUTE_KIND_MAP, ROUTE_SUBTYPE_MAP, SPEED_ACTION_MAP,
    SPEED_KIND_MAP, SPEED_SUBTYPE_MAP,
)

TOKEN_LABELS = {
    "speed_kind": SPEED_KIND_MAP,
    "speed_sub": SPEED_SUBTYPE_MAP,
    "route_kind": ROUTE_KIND_MAP,
    "route_sub": ROUTE_SUBTYPE_MAP,
    "lateral_action": ROUTE_ACTION_MAP,
    "longitudinal_action": SPEED_ACTION_MAP,
}
TOKEN_NAMES = {head: {value: label for label, value in labels.items()} for head, labels in TOKEN_LABELS.items()}


def get_entry_point():
    return "TemporalTokenAgent"


class TemporalFiLM:
    def __init__(self, alpha):
        self.alpha = alpha
        self.previous = None

    def __call__(self, module, args, kwargs, output):
        # V3 calls ACM once with a dummy longitudinal head and then with all heads.
        # Only the full conditioning pass has the drop_action_tokens keyword.
        if self.alpha is None or "drop_action_tokens" not in kwargs:
            return None
        context, gamma, beta = output
        current = (gamma.float(), beta.float())
        if self.previous is not None:
            current = tuple(torch.lerp(old, new, self.alpha) for old, new in zip(self.previous, current))
        self.previous = tuple(value.detach() for value in current)
        return context, current[0].to(gamma.dtype), current[1].to(beta.dtype)


class TemporalTokenAgent(TokenDriveAgent):
    def setup(self, path_to_conf_file, route_index=None):
        super().setup(path_to_conf_file, route_index)
        mode = os.environ["TEMPORAL_FILM_MODE"]
        if mode not in ("off", "on"):
            raise ValueError(f"Unknown temporal FiLM mode: {mode}")
        alpha = float(os.environ["TEMPORAL_FILM_ALPHA"]) if mode == "on" else None
        if alpha is not None and not 0 < alpha <= 1:
            raise ValueError("Temporal FiLM alpha must be in (0, 1].")
        self._logits = {}
        self._waypoints = None
        self._frame_log = Path(os.environ["TEMPORAL_TOKEN_FRAMES"]).open("x", buffering=1)
        self._handles = [
            self.model.ctx_head.register_forward_hook(self._capture_context),
            self.model.lat_action_head.register_forward_hook(self._capture_lateral),
            self.model.lon_action_head.register_forward_hook(self._capture_longitudinal),
            self.model.acm.register_forward_hook(TemporalFiLM(alpha), with_kwargs=True),
        ]
        print(f"[tokens] temporal FiLM mode={mode} alpha={alpha}", flush=True)

    def _capture_context(self, _module, _args, output):
        self._logits.update(output)

    def _capture_lateral(self, _module, _args, output):
        self._logits["lateral_action"] = output

    def _capture_longitudinal(self, _module, _args, output):
        self._logits["longitudinal_action"] = output

    def control_pid(self, route_waypoints, velocity, speed_waypoints):
        # Capture trajectories after the original within-frame waypoint filter.
        self._waypoints = {
            "speed_waypoints": speed_waypoints[0].detach().float().cpu().tolist(),
            "route_waypoints": route_waypoints[0].detach().float().cpu().tolist(),
        }
        return super().control_pid(route_waypoints, velocity, speed_waypoints)

    def run_step(self, input_data, timestamp, sensors=None):
        self._logits.clear()
        self._waypoints = None
        control = super().run_step(input_data, timestamp, sensors)
        tokens = None
        if self._waypoints is not None:
            if set(self._logits) != set(TOKEN_LABELS):
                raise RuntimeError("The six token heads were not captured on this policy tick.")
            tokens = {}
            for head, logits in self._logits.items():
                probabilities = logits[0].detach().float().softmax(-1).cpu()
                index = int(probabilities.argmax())
                tokens[head] = {"probabilities": probabilities.tolist(),
                                "argmax": index, "label": TOKEN_NAMES[head][index]}

        velocity = self.hero_actor.get_velocity()
        motion = self.metric_info.get(self.step)
        row = {
            "step": self.step, "frame": GameTime.get_frame(), "sensor_frame": int(input_data["rgb_0"][0]),
            "simulation_time_s": float(timestamp), "carla_elapsed_s": GameTime.get_carla_time(),
            "hlc": int(self.driving_input.hlc.item()), "tokens": tokens,
            "speed_waypoints": None, "route_waypoints": None,
            "scored_frame": motion is not None,
            "motion": dict(motion or self.get_metric_info(), velocity=[velocity.x, velocity.y, velocity.z],
                           speed_mps=velocity.length()),
            "control": {"brake": float(control.brake), "throttle": float(control.throttle),
                        "steer": float(control.steer)},
        }
        if self._waypoints is not None:
            row.update(self._waypoints)
        self._frame_log.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        return control

    def destroy(self, results=None):
        for handle in getattr(self, "_handles", ()):
            handle.remove()
        if hasattr(self, "_frame_log"):
            self._frame_log.close()
        super().destroy(results)
