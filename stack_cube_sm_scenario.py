#!/usr/bin/env python3
"""
Franka Cube Stacking & Unstacking Demo — Multi-env with state machine.

Choreographed Scenario:
- Stage 1 (0s to 20s): Stack and unstack accurately, no jitter, no freeze.
- Stage 2 (20s to 40s): Stack and unstack with strong jitter.
- Stage 3 (40s to 60s): Stack and unstack with light jitter; sometimes freezes while gripping and releases the cube.
- Stage 4 (60s to 80s): Strong chaotic jitter, waving arms, and random gripper toggles.
- At 80s, the entire scenario resets back to Stage 1.

Usage:
    conda activate env_isaaclab
    cd /home/truongnq/Desktop/3cube
    python stack_cube_sm_scenario.py --num_envs 4
    python stack_cube_sm_scenario.py --num_envs 4 --no-video  # run without recording
"""

"""Launch Omniverse first."""

import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Multi-env Franka choreographed demo.")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--debug_env_logs", action="store_true", default=False)
parser.add_argument("--video", action=argparse.BooleanOptionalAction, default=True, help="Record an mp4 video.")
parser.add_argument("--video_length", type=int, default=3000, help="Length of the recorded video in env steps.")
parser.add_argument("--video_seconds", type=float, default=120.0,
                    help="Target recorded video duration in seconds; overrides --video_length when > 0.")
parser.add_argument("--video_folder", type=str, default="videos/stack_cube_scenario", help="Directory for mp4 output.")
parser.add_argument("--video_fps", type=int, default=60, help="Final FPS for the mp4; capture FPS preserves sim speed.")
parser.add_argument("--video_width", type=int, default=2048, help="Recorded video frame width in pixels.")
parser.add_argument("--video_height", type=int, default=1080, help="Recorded video frame height in pixels.")
parser.add_argument("--cam_eye", type=float, nargs=3, default=[6.394, 5.831, 3.054], metavar=("X", "Y", "Z"),
                    help="Override recording camera eye position; read it from the IsaacLab Viewer panel or the /OmniverseKit_persp console snippet.")
parser.add_argument("--cam_lookat", type=float, nargs=3, default=[5.174, 4.642, 2.006], metavar=("X", "Y", "Z"),
                    help="Override recording camera look-at target.")
parser.add_argument("--cam_origin", type=str, default="world", choices=["world", "env"],
                    help="Frame of reference for --cam_eye/--cam_lookat. Use 'world' for absolute coords read from the viewport camera.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.video:
    args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything else."""

import math
import os
import shutil
import subprocess
import numpy as np
import gymnasium as gym
import torch
import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets.rigid_object.rigid_object_data import RigidObjectData
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg


# ── State Machine ──────────────────────────────────────────────────────────

class S:
    REST = 0
    ABOVE_PICK = 1
    DOWN_PICK = 2
    GRASP = 3
    LIFT = 4
    ABOVE_PLACE = 5
    DOWN_PLACE = 6
    RELEASE = 7
    RETREAT = 8
    NEXT = 9
    DONE = 10


WAIT = {
    S.REST: 0.1,
    S.GRASP: 0.35,
    S.RELEASE: 0.2,
    S.DONE: 1.0,
}

STATE_NAMES = [
    "REST", "ABOVE_PICK", "DOWN_PICK", "GRASP", "LIFT",
    "ABOVE_PLACE", "DOWN_PLACE", "RELEASE", "RETREAT", "NEXT", "DONE",
]

CARRYING_STATES = {S.GRASP, S.LIFT, S.ABOVE_PLACE, S.DOWN_PLACE}

SCENARIO_STAGE_NAMES = {
    1: "Stage 1 NORMAL | stack/unstack, no jitter, no freeze",
    2: "Stage 2 STRONG JITTER | stack/unstack with vibration",
    3: "Stage 3 LIGHT JITTER + RANDOM DROP | gripper opens randomly while carrying",
    4: "Stage 4 CHAOS | strong jitter + wave arms + random gripper",
}

FLIP_QUAT = torch.tensor([0.0, 1.0, 0.0, 0.0])


def scenario_stage(global_time: float) -> tuple[int, str]:
    if global_time < 30.0:
        stage = 1
    elif global_time < 60.0:
        stage = 2
    elif global_time < 90.0:
        stage = 3
    else:
        stage = 4
    return stage, SCENARIO_STAGE_NAMES[stage]


def format_env_ids(env_ids, max_count: int = 12) -> str:
    values = env_ids.detach().cpu().tolist() if isinstance(env_ids, torch.Tensor) else list(env_ids)
    shown = values[:max_count]
    suffix = "" if len(values) <= max_count else f"...(+{len(values) - max_count})"
    return f"{len(values)} envs {shown}{suffix}"


def natural_video_fps(env_cfg) -> int:
    """FPS that keeps one recorded frame per env step at real simulation speed."""
    return max(1, int(round(1.0 / (env_cfg.sim.dt * env_cfg.decimation))))


def ffmpeg_executable() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe is not None:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


class StreamingVideoWriter:
    """Pipe rendered frames straight into ffmpeg instead of hoarding them in RAM.

    ``gym.wrappers.RecordVideo`` appends every frame to a list and encodes once
    at close, which is 6.3 MiB per frame at 2048x1080 -- a 3-minute take needs
    ~22 GiB and gets OOM-killed on a 32 GB box. Writing each frame as it is
    rendered keeps memory flat at a few hundred MB however long the take runs,
    and leaves a playable file behind if the run is interrupted.

    ffmpeg resamples from the sim's natural rate to ``target_fps`` in the same
    pass, so the separate re-encode step the other stage scripts do is gone.
    """

    def __init__(self, folder: str, capture_fps: int, target_fps: int, name: str = "rl-video-step-0.mp4"):
        self.path = os.path.join(folder, name)
        self.capture_fps = capture_fps
        self.target_fps = target_fps if target_fps > 0 else capture_fps
        self.proc = None
        self.frames = 0
        self.size = None
        os.makedirs(folder, exist_ok=True)

    def _start(self, width: int, height: int):
        ffmpeg = ffmpeg_executable()
        if ffmpeg is None:
            raise SystemExit("[ERROR] No ffmpeg found (neither on PATH nor via imageio_ffmpeg). "
                             "Install one, or re-run with --no-video.")
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", str(self.capture_fps), "-i", "-",
            "-vf", f"fps={self.target_fps}",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", self.path,
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.size = (width, height)
        print(f"[INFO] Streaming video to: {os.path.abspath(self.path)} "
              f"({width}x{height}, captured at {self.capture_fps} fps, written at {self.target_fps} fps)", flush=True)

    def write(self, frame):
        if frame is None:
            return
        frame = np.ascontiguousarray(frame, dtype=np.uint8)
        height, width = frame.shape[0], frame.shape[1]
        if self.proc is None:
            self._start(width, height)
        elif (width, height) != self.size:
            # The viewport can only change size if something reconfigured it
            # mid-run; ffmpeg was started for one size and cannot switch.
            print(f"[WARN] Frame size changed {self.size} -> {(width, height)}; dropping frame.", flush=True)
            return
        try:
            self.proc.stdin.write(frame.tobytes())
        except BrokenPipeError:
            print("[WARN] ffmpeg exited early; stopping capture.", flush=True)
            self.proc = None
            return
        self.frames += 1

    def close(self):
        if self.proc is None:
            return
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass
        code = self.proc.wait()
        self.proc = None
        if code != 0:
            print(f"[WARN] ffmpeg exited with code {code}; {self.path} may be truncated.", flush=True)
            return
        size_mb = os.path.getsize(self.path) / (1024 * 1024) if os.path.exists(self.path) else 0.0
        seconds = self.frames / max(self.capture_fps, 1)
        print(f"[INFO] Final video: {self.path} ({self.frames} frames, {seconds:.1f}s, "
              f"{self.target_fps} fps, {size_mb:.1f} MB).", flush=True)


def yaw_from_quat(q: torch.Tensor) -> torch.Tensor:
    """Extract yaw (rotation about world z) from a (N, 4) wxyz quaternion."""
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def wrap_quarter(yaw: torch.Tensor) -> torch.Tensor:
    """Wrap yaw to (-pi/4, pi/4]."""
    return ((yaw + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0


def _ee_quat_from_yaw(yaw: torch.Tensor) -> torch.Tensor:
    half = yaw * 0.5
    c, s = torch.cos(half), torch.sin(half)
    zero = torch.zeros_like(c)
    return torch.stack((zero, c, s, zero), dim=-1)


def quat_conjugate(q: torch.Tensor) -> torch.Tensor:
    """Conjugate of quaternion q (N, 4) in wxyz format."""
    w, x, y, z = q.unbind(-1)
    return torch.stack((w, -x, -y, -z), dim=-1)


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vector v (N, 3) by quaternion q (N, 4) in wxyz format."""
    w, x, y, z = q.unbind(-1)
    q_xyz = torch.stack((x, y, z), dim=-1)
    uv = torch.cross(q_xyz, v, dim=-1)
    uuv = torch.cross(q_xyz, uv, dim=-1)
    return v + 2.0 * (uv * w.unsqueeze(-1) + uuv)


def _angular_dist_mod_pi(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Shortest distance between two angles modulo π."""
    d = (a - b + math.pi / 2.0) % math.pi - math.pi / 2.0
    return torch.abs(d)


def grasp_yaw_avoiding(
    pick_pos: torch.Tensor,
    pick_quat: torch.Tensor,
    obstacles_pos: torch.Tensor,
) -> torch.Tensor:
    """Pick the best gripper yaw to grasp a cube while keeping jaws away from obstacles."""
    cube_yaw = wrap_quarter(yaw_from_quat(pick_quat))

    # Pick the NEAREST obstacle (xy distance).
    dxy = obstacles_pos[..., :2] - pick_pos[:, None, :2]  # (N, K, 2)
    d2 = (dxy * dxy).sum(dim=-1)                          # (N, K)
    nearest = d2.argmin(dim=-1)                           # (N,)
    sel = nearest[:, None, None].expand(-1, 1, 2)         # (N, 1, 2)
    nearest_xy = obstacles_pos[..., :2].gather(1, sel).squeeze(1)  # (N, 2)
    min_d = d2.gather(1, nearest[:, None]).squeeze(-1)    # (N,)

    diff = pick_pos[:, :2] - nearest_xy
    pref_yaw = torch.atan2(diff[..., 1], diff[..., 0])

    cand1 = cube_yaw
    cand2 = cube_yaw + math.pi / 2.0

    use1 = _angular_dist_mod_pi(cand1, pref_yaw) <= _angular_dist_mod_pi(cand2, pref_yaw)
    chosen = torch.where(use1, cand1, cand2)

    too_close = min_d < 1.0e-6
    return torch.where(too_close, cube_yaw, chosen)


def desired_ee_quat_aligned_with_cube(
    pick_pos: torch.Tensor,
    pick_quat: torch.Tensor,
    obstacles_pos: torch.Tensor,
) -> torch.Tensor:
    """End-effector quaternion: gripper down, yaw aligned with cube faces, jaws clear of obstacles."""
    yaw = grasp_yaw_avoiding(pick_pos, pick_quat, obstacles_pos)
    return _ee_quat_from_yaw(yaw)


class StackSM:
    """P-control state machine with orientation correction and alignment."""

    def __init__(self, dt, num_envs, device, debug_env_logs=False):
        self.dt = dt
        self.N = num_envs
        self.dev = device
        self.debug_env_logs = debug_env_logs

        # Global scenario timer
        self.global_time = 0.0

        self.state = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.timer = torch.zeros(num_envs, device=device)
        self.phase = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.phase_timer = torch.zeros(num_envs, device=device)
        self.saved_pick_pos = torch.zeros(num_envs, 3, device=device)
        self.saved_pick_quat = (
            FLIP_QUAT.to(device).unsqueeze(0).expand(num_envs, -1).clone()
        )

        # Track original positions and orientations of cube 2 and cube 3 on the table
        self.c2_init = torch.zeros(num_envs, 3, device=device)
        self.c3_init = torch.zeros(num_envs, 3, device=device)
        self.c2_init_q = torch.zeros(num_envs, 4, device=device)
        self.c3_init_q = torch.zeros(num_envs, 4, device=device)
        self.c2_init_q[:, 0] = 1.0
        self.c3_init_q[:, 0] = 1.0
        self.init_saved = torch.zeros(num_envs, dtype=torch.bool, device=device)

        # Stage 3 random gripper drop timer per env
        self.drop_timer = torch.zeros(num_envs, device=device)
        self.drop_duration = 0.5       # gripper stays open for 0.5s
        self.drop_trigger_prob = 0.015  # ~1.5% per step → average ~3.3s of carrying before trigger

        # Grasp offsets at grasp time:
        self.grasp_offset_yaw = torch.zeros(num_envs, device=device)
        self.grasp_offset_pos = torch.zeros(num_envs, 3, device=device)

        # Tuning parameters (same as original stack_cube_sm)
        self.kp = 3.0
        self.kr = 4.0
        self.dpos_clamp = 0.60
        self.drot_clamp = 1.20
        self.action_alpha = 0.35
        self.dist_th_tight = 0.012
        self.dist_th_loose = 0.05
        self.rot_th = 0.15
        self.hover = 0.14
        self.cube_h = 0.045
        self.place_margin = 0.006
        self.slow_speed_scale = 0.4

        # Previous action for EMA smoothing.
        self.prev_action = torch.zeros(num_envs, 7, device=device)
        self.prev_action[:, 6] = 1.0

    def reset_idx(self, ids):
        self.state[ids] = S.REST
        self.timer[ids] = 0.0
        self.phase[ids] = 0
        self.phase_timer[ids] = 0.0
        self.saved_pick_pos[ids] = 0.0
        self.saved_pick_quat[ids] = FLIP_QUAT.to(self.dev)
        self.prev_action[ids] = 0.0
        self.prev_action[ids, 6] = 1.0  # gripper open
        self.init_saved[ids] = False
        self.grasp_offset_yaw[ids] = 0.0
        self.grasp_offset_pos[ids] = 0.0
        self.drop_timer[ids] = 0.0

    def compute(self, ee_pos, ee_quat, c1, c2, c3, c1_q, c2_q, c3_q):
        # Update global and phase timers
        self.global_time += self.dt
        self.phase_timer += self.dt

        # Decay drop timer
        self.drop_timer = torch.clamp(self.drop_timer - self.dt, min=0.0)

        # Save initial positions once per episode when env resets
        for i in range(self.N):
            if not self.init_saved[i]:
                self.c2_init[i] = c2[i].clone()
                self.c3_init[i] = c3[i].clone()
                self.c2_init_q[i] = c2_q[i].clone()
                self.c3_init_q[i] = c3_q[i].clone()
                self.init_saved[i] = True

        # In Stage 3 (60.0 <= global_time < 90.0), randomly open gripper while carrying.
        if 60.0 <= self.global_time < 90.0:
            for i in range(self.N):
                if self.drop_timer[i] == 0.0:
                    s = self.state[i].item()
                    if s in CARRYING_STATES:
                        if torch.rand(1, device=self.dev).item() < self.drop_trigger_prob:
                            self.drop_timer[i] = self.drop_duration
                            print(
                                f"[Stage 3 RANDOM DROP] env={i} state={STATE_NAMES[s]} "
                                f"phase={self.phase[i].item()} | gripper opening for {self.drop_duration:.1f}s",
                                flush=True,
                            )

        drop_mask = self.drop_timer > 0.0

        # Vectorized target calculation based on phase
        is_ph0 = (self.phase == 0).unsqueeze(-1)
        is_ph1 = (self.phase == 1).unsqueeze(-1)
        is_ph2 = (self.phase == 2).unsqueeze(-1)
        is_ph3 = (self.phase == 3).unsqueeze(-1)

        pick = (
            is_ph0.float() * c2 +
            is_ph1.float() * c3 +
            is_ph2.float() * c3 +
            is_ph3.float() * c2
        )
        place = (
            is_ph0.float() * c1 +
            is_ph1.float() * c2 +
            is_ph2.float() * self.c3_init +
            is_ph3.float() * self.c2_init
        )
        pick_q = (
            is_ph0.float() * c2_q +
            is_ph1.float() * c3_q +
            is_ph2.float() * c3_q +
            is_ph3.float() * c2_q
        )
        ch_add = (is_ph0.float() + is_ph1.float()).squeeze(-1) * self.cube_h

        # Obstacles for yaw selection:
        is_c2_pick = ((self.phase == 0) | (self.phase == 3)).unsqueeze(-1).unsqueeze(-1)
        obstacles = torch.where(
            is_c2_pick,
            torch.stack((c1, c3), dim=1),
            torch.stack((c1, c2), dim=1)
        )

        # Place target orientations depending on phase
        place_q = (
            is_ph0.float() * c1_q +
            is_ph1.float() * c2_q +
            is_ph2.float() * self.c3_init_q +
            is_ph3.float() * self.c2_init_q
        )

        pick_des_quat = desired_ee_quat_aligned_with_cube(pick, pick_q, obstacles)
        
        # Place desired orientation: target orientation + grasp offset yaw
        place_yaw = yaw_from_quat(place_q)
        place_des_yaw = place_yaw + self.grasp_offset_yaw
        place_des_quat = _ee_quat_from_yaw(place_des_yaw)

        # Select target orientation based on state
        is_pick_state = (self.state < S.GRASP).unsqueeze(-1)
        is_lift_state = ((self.state >= S.GRASP) & (self.state < S.ABOVE_PLACE)).unsqueeze(-1)
        des_quat = torch.where(
            is_pick_state,
            pick_des_quat,
            torch.where(
                is_lift_state,
                self.saved_pick_quat,
                place_des_quat
            )
        )

        # Compute translation offset in world frame
        offset_world_all = quat_rotate(des_quat, self.grasp_offset_pos)

        target = ee_pos.clone()
        gripper = torch.ones(self.N, device=self.dev)

        for i in range(self.N):
            s = self.state[i].item()
            ph = self.phase[i].item()

            if ph >= 4 and s != S.DONE:
                self.state[i] = S.DONE
                self.timer[i] = 0.0
                s = S.DONE

            p = pick[i]
            t = place[i]
            ch = ch_add[i].item()
            off_w = offset_world_all[i]

            if s == S.REST:
                target[i] = ee_pos[i]
            elif s == S.ABOVE_PICK:
                target[i] = torch.tensor([p[0], p[1], p[2] + self.hover], device=self.dev)
            elif s == S.DOWN_PICK:
                target[i] = p.clone()
            elif s == S.GRASP:
                target[i] = self.saved_pick_pos[i]
                gripper[i] = -1.0
            elif s == S.LIFT:
                target[i] = self.saved_pick_pos[i].clone()
                target[i, 2] += self.hover
                gripper[i] = -1.0
            elif s == S.ABOVE_PLACE:
                target[i] = torch.tensor([t[0], t[1], t[2] + self.hover + ch], device=self.dev) + off_w
                gripper[i] = -1.0
            elif s == S.DOWN_PLACE:
                target[i] = torch.tensor(
                    [t[0], t[1], t[2] + ch + self.place_margin], device=self.dev
                ) + off_w
                gripper[i] = -1.0
            elif s == S.RELEASE:
                target[i] = torch.tensor(
                    [t[0], t[1], t[2] + ch + self.place_margin], device=self.dev
                ) + off_w
            elif s == S.RETREAT:
                target[i] = torch.tensor([t[0], t[1], t[2] + self.hover + ch], device=self.dev) + off_w
            elif s == S.DONE:
                target[i] = ee_pos[i]

        # ── Stage 3 Gripper Drop / Stage 4 Wave Overrides ──────────────────────────

        # Stage 3: force gripper open on envs with active drop timer
        if drop_mask.any():
            gripper[drop_mask] = 1.0  # open gripper

        if 90.0 <= self.global_time < 120.0:
            # Stage 4: Chaotic failure
            t_wave = self.global_time
            for i in range(self.N):
                # Weave target in the air randomly
                target[i, 0] += 0.15 * math.sin(t_wave * 3.0 + i * 0.5)
                target[i, 1] += 0.15 * math.cos(t_wave * 3.5 + i * 0.7)
                target[i, 2] += 0.08 * math.sin(t_wave * 2.0 + i * 1.1)

                # Randomly open/close gripper to flap fingers
                if (int(t_wave * 10) + i) % 15 == 0:
                    gripper[i] = 1.0  # Open
                elif (int(t_wave * 10) + i) % 15 == 7:
                    gripper[i] = -1.0  # Close

        # === Position: P-control ===
        delta_pos = self.kp * (target - ee_pos)
        delta_pos = torch.clamp(delta_pos, -self.dpos_clamp, self.dpos_clamp)

        slow_mask = (
            (self.state == S.DOWN_PICK)
            | (self.state == S.DOWN_PLACE)
            | (self.state == S.RELEASE)
        )
        speed_scale = (
            1.0 - slow_mask.float() * (1.0 - self.slow_speed_scale)
        ).unsqueeze(-1)
        delta_pos = delta_pos * speed_scale

        # === Orientation: track per-env desired quat ===
        quat_err = math_utils.quat_mul(des_quat, math_utils.quat_conjugate(ee_quat))
        quat_err = torch.where(quat_err[:, 0:1] < 0, -quat_err, quat_err)
        axis_angle_err = math_utils.axis_angle_from_quat(quat_err)
        delta_rot = self.kr * axis_angle_err
        delta_rot = torch.clamp(delta_rot, -self.drot_clamp, self.drot_clamp)
        delta_rot = delta_rot * speed_scale

        # ── Action Jitter Overrides ───────────────────────────────────────────────

        if 30.0 <= self.global_time < 60.0:
            # Stage 2: Fixed moderate jitter.
            pos_noise = torch.randn_like(delta_pos) * 0.08
            rot_noise = torch.randn_like(delta_rot) * 0.08
            delta_pos += pos_noise
            delta_rot += rot_noise
        elif 60.0 <= self.global_time < 90.0:
            # Stage 3: Light jitter only; random joint freeze handles the dramatic failure.
            pos_noise = torch.randn_like(delta_pos) * 0.05
            rot_noise = torch.randn_like(delta_rot) * 0.05
            delta_pos += pos_noise
            delta_rot += rot_noise
        elif 90.0 <= self.global_time < 120.0:
            # Stage 4: High chaotic jitter
            pos_noise = torch.randn_like(delta_pos) * 0.30
            rot_noise = torch.randn_like(delta_rot) * 0.45
            delta_pos += pos_noise
            delta_rot += rot_noise


        # === State transitions ===
        dist = torch.norm(target - ee_pos, dim=-1)
        rot_err_norm = torch.norm(axis_angle_err, dim=-1)

        # Advance the stack/unstack state machine during every 20s stage.
        if self.global_time < 120.0:
            self.timer += self.dt

            LOOSE_POS_ONLY = {S.LIFT, S.RETREAT}
            LOOSE_WITH_ROT = {S.ABOVE_PICK, S.ABOVE_PLACE}
            TIGHT_BOTH = {S.DOWN_PICK, S.DOWN_PLACE}

            for i in range(self.N):

                s = self.state[i].item()
                d = dist[i].item()
                r = rot_err_norm[i].item()
                t = self.timer[i].item()

                advance = False
                if s == S.REST:
                    advance = (t >= WAIT[S.REST])
                elif s in LOOSE_POS_ONLY:
                    advance = d < self.dist_th_loose
                elif s in LOOSE_WITH_ROT:
                    advance = (d < self.dist_th_loose) and (r < self.rot_th)
                elif s in TIGHT_BOTH:
                    advance = (d < self.dist_th_tight) and (r < self.rot_th)
                elif s == S.GRASP:
                    advance = (t >= WAIT[S.GRASP])
                elif s == S.RELEASE:
                    advance = (t >= WAIT[S.RELEASE])
                elif s == S.NEXT:
                    advance = True
                elif s == S.DONE:
                    advance = False

                if advance:
                    if s == S.DOWN_PICK:
                        ph = self.phase[i].item()
                        if ph == 0:
                            pick_cube = c2[i]
                            pick_cube_q = c2_q[i]
                        elif ph == 1:
                            pick_cube = c3[i]
                            pick_cube_q = c3_q[i]
                        elif ph == 2:
                            pick_cube = c3[i]
                            pick_cube_q = c3_q[i]
                        elif ph == 3:
                            pick_cube = c2[i]
                            pick_cube_q = c2_q[i]
                        
                        self.saved_pick_pos[i] = ee_pos[i].clone()
                        self.saved_pick_quat[i] = des_quat[i].clone()
                        
                        gripper_yaw = yaw_from_quat(des_quat[i].unsqueeze(0)).item()
                        cube_yaw = yaw_from_quat(pick_cube_q.unsqueeze(0)).item()
                        self.grasp_offset_yaw[i] = gripper_yaw - cube_yaw
                        
                        offset_world = ee_pos[i] - pick_cube
                        q_conj = quat_conjugate(des_quat[i].unsqueeze(0))
                        offset_local = quat_rotate(q_conj, offset_world.unsqueeze(0)).squeeze(0)
                        self.grasp_offset_pos[i] = offset_local
                        
                        self.state[i] = S.GRASP
                        if self.debug_env_logs:
                            print(
                                f"[Env {i}] Grasping cube in phase {ph} at "
                                f"{self.saved_pick_pos[i].cpu().numpy()} | "
                                f"offset yaw={self.grasp_offset_yaw[i]:.3f} | "
                                f"offset pos={self.grasp_offset_pos[i].cpu().numpy()}",
                                flush=True,
                            )
                    elif s == S.NEXT:
                        ph = self.phase[i].item()
                        if ph < 3:
                            self.phase[i] = ph + 1
                            self.phase_timer[i] = 0.0
                            self.state[i] = S.REST
                            if self.debug_env_logs:
                                print(f"[Env {i}] Transitioning to Phase {ph+1}", flush=True)
                        else:
                            self.phase[i] = 4
                            self.phase_timer[i] = 0.0
                            self.state[i] = S.DONE
                            if self.debug_env_logs:
                                print(f"[Env {i}] Stacking & Unstacking complete! State: DONE.", flush=True)
                        self.timer[i] = 0.0
                    elif s == S.RETREAT:
                        self.state[i] = S.NEXT
                        self.timer[i] = 0.0
                    else:
                        self.state[i] = s + 1
                        self.timer[i] = 0.0

        actions = torch.cat([delta_pos, delta_rot, gripper.unsqueeze(-1)], dim=-1)

        a = self.action_alpha
        actions[:, :6] = a * actions[:, :6] + (1.0 - a) * self.prev_action[:, :6]
        self.prev_action = actions.clone()
        return actions

    def force_reset_mask(self) -> torch.Tensor:
        return (self.state == S.DONE) & (self.timer >= WAIT[S.DONE])

    def check_cube_lost(self, ee_pos, c2_pos, c3_pos) -> torch.Tensor:
        # Determine which cube is being carried based on phase
        is_ph0 = (self.phase == 0).unsqueeze(-1)
        is_ph1 = (self.phase == 1).unsqueeze(-1)
        is_ph2 = (self.phase == 2).unsqueeze(-1)
        is_ph3 = (self.phase == 3).unsqueeze(-1)
        
        # Target cube position
        target_cube_pos = (
            is_ph0.float() * c2_pos +
            is_ph1.float() * c3_pos +
            is_ph2.float() * c3_pos +
            is_ph3.float() * c2_pos
        )
        
        # Distance between end-effector and target cube
        dist_ee_cube = torch.norm(ee_pos - target_cube_pos, dim=-1)
        
        # Check if in LIFT, ABOVE_PLACE, or DOWN_PLACE states
        is_carrying = (self.state == S.LIFT) | (self.state == S.ABOVE_PLACE) | (self.state == S.DOWN_PLACE)
        
        # We consider the cube lost if it is further than 0.08m from the end-effector
        # while in carrying states
        lost = is_carrying & (dist_ee_cube > 0.08)
        return lost

    def check_phase_timeout(self) -> torch.Tensor:
        # Timeout if current phase has taken longer than 12.0 seconds
        # and the robot is not yet DONE (phase < 4)
        return (self.phase < 4) & (self.phase_timer > 12.0)


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    task = "Isaac-Stack-Cube-Franka-IK-Rel-v0"
    env_cfg = parse_env_cfg(
        task, device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
    )

    # Disable episode length reset within Isaac Sim (we reset manually at 80.0s)
    env_cfg.episode_length_s = 150.0
    if args_cli.video:
        env_cfg.viewer.resolution = (args_cli.video_width, args_cli.video_height)
    if args_cli.cam_origin is not None:
        env_cfg.viewer.origin_type = args_cli.cam_origin
    if args_cli.cam_eye is not None:
        env_cfg.viewer.eye = tuple(args_cli.cam_eye)
    if args_cli.cam_lookat is not None:
        env_cfg.viewer.lookat = tuple(args_cli.cam_lookat)
    video_capture_fps = natural_video_fps(env_cfg)
    if args_cli.video_seconds > 0:
        args_cli.video_length = int(round(args_cli.video_seconds * video_capture_fps))

    # Colors in LINEAR color space (converted from sRGB).
    # sRGB → linear: ((x + 0.055) / 1.055) ^ 2.4  (for x > 0.04045)
    cube_colors = {
        "cube_1": (0.0, 0.233, 1.0),   # sRGB #0084ff → linear
        "cube_2": (1.0, 0.0, 0.0),     # #ff0000 (unchanged, 0 and 1 are same in both spaces)
        "cube_3": (1.0, 1.0, 0.0),     # #ffff00 (unchanged)
    }
    for cube_name, color in cube_colors.items():
        getattr(env_cfg.scene, cube_name).spawn.visual_material = sim_utils.PreviewSurfaceCfg(
            diffuse_color=color,
            roughness=0.45,
        )

    # Disable standard terminations completely (we will handle resets manually)
    if hasattr(env_cfg, "terminations"):
        if hasattr(env_cfg.terminations, "success"):
            env_cfg.terminations.success = None
        for term_name in ["cube_1_dropping", "cube_2_dropping", "cube_3_dropping"]:
            if hasattr(env_cfg.terminations, term_name):
                setattr(env_cfg.terminations, term_name, None)

    print(f"[INFO] Task: {task} | num_envs: {args_cli.num_envs}", flush=True)
    recorder = None
    if args_cli.video:
        env = gym.make(task, cfg=env_cfg, render_mode="rgb_array")
        recorder = StreamingVideoWriter(args_cli.video_folder, video_capture_fps, args_cli.video_fps)
        video_dir = os.path.abspath(args_cli.video_folder)
        print(
            f"({args_cli.video_width}x{args_cli.video_height}, "
            f"capture {video_capture_fps} fps -> final {args_cli.video_fps} fps)",
            flush=True,
        )
        print(
            f"[INFO] Video will finalize after {args_cli.video_length} env steps "
            f"(~{args_cli.video_length / video_capture_fps:.1f}s playback).",
            flush=True,
        )
    else:
        env = gym.make(task, cfg=env_cfg)
    print(f"[INFO] Action space: {env.action_space.shape}", flush=True)
    obs, info = env.reset()
    print(f"[INFO] Running! Choreographed demo starting.", flush=True)
    for stage_id in range(1, 5):
        print(f"[INFO] {SCENARIO_STAGE_NAMES[stage_id]}", flush=True)

    sm = StackSM(
        dt=env_cfg.sim.dt * env_cfg.decimation,
        num_envs=env.unwrapped.num_envs,
        device=env.unwrapped.device,
        debug_env_logs=args_cli.debug_env_logs,
    )

    step = 0
    last_stage_num = 0
    try:
        while simulation_app.is_running():
            with torch.inference_mode():
                # Check scenario reset
                if sm.global_time >= 120.0:
                    sm.global_time = 0.0
                    env.unwrapped._reset_idx(torch.arange(sm.N, device=sm.dev))
                    sm.reset_idx(torch.arange(sm.N, device=sm.dev))
                    last_stage_num = 0
                    print(f"[{step:5d}] Scenario complete at 80s. Resetting choreography to Stage 1.", flush=True)

                ee_frame = env.unwrapped.scene["ee_frame"]
                ee_pos = ee_frame.data.target_pos_w[..., 0, :].clone() - env.unwrapped.scene.env_origins
                ee_quat = ee_frame.data.target_quat_w[..., 0, :].clone()

                c1 = env.unwrapped.scene["cube_1"]
                c2 = env.unwrapped.scene["cube_2"]
                c3 = env.unwrapped.scene["cube_3"]
                origins = env.unwrapped.scene.env_origins
                c1_pos = c1.data.root_pos_w - origins
                c2_pos = c2.data.root_pos_w - origins
                c3_pos = c3.data.root_pos_w - origins
                c1_q = c1.data.root_quat_w
                c2_q = c2.data.root_quat_w
                c3_q = c3.data.root_quat_w

                actions = sm.compute(ee_pos, ee_quat, c1_pos, c2_pos, c3_pos, c1_q, c2_q, c3_q)
                stage_num, stage_name = scenario_stage(sm.global_time)
                if stage_num != last_stage_num:
                    print(f"[{step:5d}] >>> {stage_name} (t={sm.global_time:.1f}s) <<<", flush=True)
                    last_stage_num = stage_num

                obs, rew, terminated, truncated, info = env.step(actions)
                if recorder is not None:
                    recorder.write(env.render())

                # Manual Reset detection when cube drops off the table
                # Since the table surface is at z = 0.0, any cube z center < 0.01 means it has fallen off the table
                cube_dropped = (c1_pos[:, 2] < 0.01) | (c2_pos[:, 2] < 0.01) | (c3_pos[:, 2] < 0.01)

                # Detect if robot lost/dropped the cube during carrying (Stage 1 & 2 only)
                if sm.global_time < 60.0:
                    cube_lost = sm.check_cube_lost(ee_pos, c2_pos, c3_pos)
                else:
                    cube_lost = torch.zeros(sm.N, dtype=torch.bool, device=sm.dev)

                # Detect phase timeout (Stage 1, 2, & 3 only)
                if sm.global_time < 90.0:
                    phase_timeout = sm.check_phase_timeout()
                else:
                    phase_timeout = torch.zeros(sm.N, dtype=torch.bool, device=sm.dev)

                # If we are in Stage 1, 2, or 3, we reset if a cube is dropped or a phase times out.
                # In Stage 4, we do not reset.
                if sm.global_time < 90.0:
                    reset_mask = cube_dropped | phase_timeout
                    if sm.global_time < 60.0:
                        reset_mask = reset_mask | cube_lost
                else:
                    reset_mask = torch.zeros(sm.N, dtype=torch.bool, device=sm.dev)

                # Also force reset if state machine reaches DONE (roundtrip complete) in Stage 1, 2, or 3
                if sm.global_time < 90.0:
                    reset_mask = reset_mask | sm.force_reset_mask()

                if reset_mask.any():
                    reset_ids = reset_mask.nonzero(as_tuple=False).squeeze(-1)
                
                    reasons = []
                    dropped_ids = (reset_mask & cube_dropped).nonzero(as_tuple=False).squeeze(-1)
                    if dropped_ids.numel() > 0:
                        reasons.append(f"dropped off table: {format_env_ids(dropped_ids)}")
                
                    lost_ids = (reset_mask & cube_lost).nonzero(as_tuple=False).squeeze(-1)
                    if lost_ids.numel() > 0:
                        reasons.append(f"lost/failed grasp: {format_env_ids(lost_ids)}")
                
                    timeout_ids = (reset_mask & phase_timeout).nonzero(as_tuple=False).squeeze(-1)
                    if timeout_ids.numel() > 0:
                        reasons.append(f"phase timeout: {format_env_ids(timeout_ids)}")
                
                    done_ids = (reset_mask & sm.force_reset_mask()).nonzero(as_tuple=False).squeeze(-1)
                    if done_ids.numel() > 0:
                        reasons.append(f"completed cycle: {format_env_ids(done_ids)}")
                
                    env.unwrapped._reset_idx(reset_ids)
                    sm.reset_idx(reset_ids)
                
                    reason_str = " | ".join(reasons)
                    print(f"[{step:5d}] manual-reset: {reason_str}", flush=True)

                dones = terminated | truncated
                if dones.any():
                    done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
                    sm.reset_idx(done_ids)
                    print(f"[{step:5d}] env-reset: {format_env_ids(done_ids)}", flush=True)

                step += 1
                if step == 1 or step % 100 == 0:
                    sn = [STATE_NAMES[s] for s in sm.state.tolist()]
                    ph = sm.phase.tolist()
                    _, stage_name = scenario_stage(sm.global_time)
                    dropping_envs = (sm.drop_timer > 0.0).nonzero(as_tuple=False).squeeze(-1).tolist()
                    print(
                        f"[{step:5d}] t={sm.global_time:.1f}s | {stage_name} | "
                        f"states={sn} ph={ph} dropping_envs={dropping_envs}",
                        flush=True,
                    )

                if args_cli.video and step >= args_cli.video_length:
                    print(
                        f"[{step:5d}] Video length reached. Closing env to finalize mp4 in "
                        f"{os.path.abspath(args_cli.video_folder)}",
                        flush=True,
                    )
                    break

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted -- finalising the video written so far.", flush=True)
    if recorder is not None:
        recorder.close()
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
