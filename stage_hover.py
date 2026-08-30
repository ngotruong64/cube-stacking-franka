#!/usr/bin/env python3
"""
Stage HOVER — a policy stuck mid-training at the approach-to-grasp step.

Meant to read like an RL run that has learned to fly to the cube but never
learned to close on it. The arm hunts in a tight, noisy orbit just above the
cube, periodically commits to a descent as if it finally found the grasp point,
fumbles at the bottom (fingers twitch shut and pop straight back open), backs
off, and starts hunting again. It never picks anything up.

The un-converged look comes from two noise scales layered on the orbit:
  * a slow Ornstein-Uhlenbeck drift, so the search wanders off and re-centres
    over seconds -- like exploration noise on the policy output;
  * per-step white noise on the action, for the frame-to-frame twitch.

Usage:
    conda activate env_isaaclab
    cd /home/truongnq/Desktop/3cube
    python stage_hover.py --num_envs 4
    python stage_hover.py --num_envs 4 --no-video
    python stage_hover.py --num_envs 4 --explore_drift 0.04 --act_noise 0.10  # earlier in training
    python stage_hover.py --num_envs 4 --explore_drift 0.01 --act_noise 0.02  # nearly converged
    python stage_hover.py --num_envs 4 --bg_color blue --key_light 2500              # dark blue backdrop
"""

"""Launch Omniverse first."""

import argparse
from isaaclab.app import AppLauncher

# Background presets: dome-light colors in linear 0-1 RGB.
BG_PRESETS = {
    "white": (0.75, 0.75, 0.75),   # stock Isaac Lab sky
    "grey": (0.35, 0.35, 0.35),
    "black": (0.0, 0.0, 0.0),      # special-cased: hides the sky, keeps the lighting
    "blue": (0.06, 0.13, 0.30),
    "sky": (0.35, 0.55, 0.85),
    "teal": (0.05, 0.24, 0.26),
    "green": (0.10, 0.26, 0.12),
    "purple": (0.16, 0.09, 0.30),
    "warm": (0.55, 0.34, 0.18),
    "red": (0.32, 0.06, 0.07),
}


def resolve_bg_color(values):
    """Parse --bg_color: preset name, #rrggbb hex, or three 0-1 floats."""
    if len(values) == 3:
        return tuple(float(v) for v in values)
    if len(values) != 1:
        raise SystemExit(f"--bg_color takes a name, a hex string, or 3 floats (got {len(values)} values).")
    token = values[0].strip().lower()
    if token in BG_PRESETS:
        return BG_PRESETS[token]
    if token.startswith("#") and len(token) == 7:
        return tuple(int(token[i:i + 2], 16) / 255.0 for i in (1, 3, 5))
    raise SystemExit(f"Unknown --bg_color '{values[0]}'. Presets: {', '.join(sorted(BG_PRESETS))}.")


parser = argparse.ArgumentParser(description="Stage HOVER: policy stuck at the grasp-approach step.")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--debug_env_logs", action="store_true", default=False)
parser.add_argument("--video", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--video_length", type=int, default=3000)
parser.add_argument("--video_seconds", type=float, default=120.0,
                    help="Target recorded video duration in seconds; overrides --video_length when > 0.")
parser.add_argument("--video_folder", type=str, default="videos/stage_hover")
parser.add_argument("--video_fps", type=int, default=60)
parser.add_argument("--video_width", type=int, default=2048)
parser.add_argument("--video_height", type=int, default=1080)
parser.add_argument("--cam_eye", type=float, nargs=3, default=[6.394, 5.831, 3.054], metavar=("X", "Y", "Z"),
                    help="Override recording camera eye position; read it from the IsaacLab Viewer panel or the /OmniverseKit_persp console snippet.")
parser.add_argument("--cam_lookat", type=float, nargs=3, default=[5.174, 4.642, 2.006], metavar=("X", "Y", "Z"),
                    help="Override recording camera look-at target.")
parser.add_argument("--cam_origin", type=str, default="world", choices=["world", "env"],
                    help="Frame of reference for --cam_eye/--cam_lookat. Use 'world' for absolute coords read from the viewport camera.")
# ── What it is hunting for ──
parser.add_argument("--target_cube", type=str, default="cube_1", choices=["cube_1", "cube_2", "cube_3"],
                    help="The cube the policy is trying (and failing) to grasp.")
# ── Hunting orbit ──
parser.add_argument("--hunt_height", type=float, nargs=2, default=[0.130, 0.190], metavar=("MIN", "MAX"),
                    help="Height above the cube centre while circling and searching; breathes between MIN and MAX.")
parser.add_argument("--hunt_radius", type=float, nargs=2, default=[0.030, 0.060], metavar=("MIN", "MAX"),
                    help="Radius of the search orbit in metres; breathes between MIN and MAX.")
parser.add_argument("--hunt_rate", type=float, default=2.4,
                    help="Orbit angular speed in rad/s. Negative reverses the direction.")
parser.add_argument("--breathe", type=float, default=0.22,
                    help="Frequency in Hz of the slow radius/height modulation.")
# ── The failed grasp attempt ──
parser.add_argument("--attempt_every", type=float, nargs=2, default=[1.6, 4.5], metavar=("MIN", "MAX"),
                    help="Random seconds of hunting between grasp attempts. Set MIN very large to hunt forever and never dip.")
parser.add_argument("--dip_height", type=float, default=0.090,
                    help="Height above the cube centre the arm descends to on an attempt. StackSM grasps at 0.0; stopping short is the whole point. Values below ~0.075 get clamped by the safety floor.")
parser.add_argument("--dip_time", type=float, default=0.55, help="Seconds spent descending on an attempt.")
parser.add_argument("--fumble_time", type=float, default=0.40, help="Seconds spent fumbling at the bottom before giving up.")
parser.add_argument("--retreat_time", type=float, default=0.45, help="Seconds spent climbing back to hunting height.")
parser.add_argument("--dip_radius_scale", type=float, default=0.35,
                    help="The orbit tightens by this factor while committing, as if zeroing in on the grasp point.")
parser.add_argument("--no_attempts", action="store_true", default=False,
                    help="Never dip. Pure noisy hovering, stuck one step earlier.")
# ── Un-converged policy noise ──
parser.add_argument("--explore_drift", type=float, default=0.022,
                    help="Std-dev in metres of the slow Ornstein-Uhlenbeck wander of the search centre. This is the knob that reads as 'how far into training'.")
parser.add_argument("--explore_tau", type=float, default=1.1,
                    help="Correlation time in seconds of that wander. Larger = slower, lazier drift.")
parser.add_argument("--act_noise", type=float, default=0.055,
                    help="Per-step Gaussian noise sigma on delta_pos, for frame-to-frame twitch.")
parser.add_argument("--rot_noise", type=float, default=0.110,
                    help="Per-step Gaussian noise sigma on delta_rot.")
parser.add_argument("--grip_twitch", type=float, default=0.35,
                    help="Probability per second that the fingers twitch open/shut while hunting. 0 disables.")
parser.add_argument("--yaw_amp", type=float, default=0.30,
                    help="Wrist yaw sway in radians, rocking in step with the orbit. 0 pins the wrist.")
parser.add_argument("--yaw_hold", type=float, default=0.0, help="Fixed wrist yaw offset in radians.")
parser.add_argument("--yaw_drift", type=float, default=0.55,
                    help="Std-dev in radians of a slow wander added to the wrist yaw, so the gripper opening keeps rotating instead of holding one angle.")
parser.add_argument("--tilt_amp", type=float, default=0.26,
                    help="Std-dev in radians of the slow wander that tips the gripper off vertical. 0 keeps it pointing straight down.")
parser.add_argument("--tilt_max", type=float, default=0.50,
                    help="Hard cap in radians on how far off vertical the gripper may tip, so the IK stays well-conditioned.")
parser.add_argument("--tilt_spin", type=float, default=1.3,
                    help="Rate in rad/s at which the tilt direction sweeps around, making the gripper axis cone rather than rock in one plane.")
parser.add_argument("--rot_tau", type=float, default=1.4,
                    help="Correlation time in seconds of the yaw/tilt wander.")
parser.add_argument("--speed", type=float, default=1.0,
                    help="Tracking stiffness scale (multiplies the position/rotation gains, not the orbit rate).")
parser.add_argument("--seed", type=int, default=None, help="Seed the per-env phase/noise RNG for a repeatable take.")
parser.add_argument("--bg_color", type=str, nargs="+", default=None, metavar="COLOR",
                    help="Background (dome-light) color: a preset name, a #rrggbb hex, or three 0-1 floats. "
                         "Presets: " + ", ".join(sorted(BG_PRESETS)) + ". 'black' hides the sky instead of "
                         "dimming the light, so the scene stays lit.")
parser.add_argument("--bg_intensity", type=float, default=None,
                    help="Dome-light intensity (stock env uses 3000). Lower = darker sky and darker scene.")
parser.add_argument("--key_light", type=float, default=0.0,
                    help="Add a white distant key light of this intensity. Use with a saturated --bg_color to keep "
                         "the robots neutrally lit instead of tinted by the dome.")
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
import gymnasium as gym
import numpy as np
import torch
import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg


# ── Attempt cycle ──────────────────────────────────────────────────────────

class A:
    HUNT = 0       # circling above the cube, searching
    DIP = 1        # descending, "found it"
    FUMBLE = 2     # at the bottom, fingers twitch, nothing gets grasped
    RETREAT = 3    # climbing back up to try again


ATTEMPT_NAMES = ["HUNT", "DIP", "FUMBLE", "RETREAT"]


def format_env_ids(env_ids, max_count: int = 12) -> str:
    values = env_ids.detach().cpu().tolist() if isinstance(env_ids, torch.Tensor) else list(env_ids)
    shown = values[:max_count]
    suffix = "" if len(values) <= max_count else f"...(+{len(values) - max_count})"
    return f"{len(values)} envs {shown}{suffix}"


def natural_video_fps(env_cfg) -> int:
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


def _ee_quat_from_yaw(yaw: torch.Tensor) -> torch.Tensor:
    """Gripper pointing straight down, rotated by `yaw` about world Z."""
    half = yaw * 0.5
    c, s = torch.cos(half), torch.sin(half)
    zero = torch.zeros_like(c)
    return torch.stack((zero, c, s, zero), dim=-1)


# ── Stuck-policy state machine ─────────────────────────────────────────────

class StuckGraspSM:
    """Hunt above a cube, attempt a grasp, fail, repeat -- forever.

    Unlike StackSM there is no phase and no progress: the cycle never reaches a
    grasp, so nothing is ever carried and nothing ever completes. Fully
    vectorised -- no per-env Python loop.
    """

    def __init__(self, dt, num_envs, device, debug_env_logs=False):
        self.dt = dt
        self.N = num_envs
        self.dev = device
        self.debug_env_logs = debug_env_logs
        self.global_time = 0.0

        h_lo, h_hi = args_cli.hunt_height
        r_lo, r_hi = args_cli.hunt_radius
        self.h_mid, self.h_amp = 0.5 * (h_lo + h_hi), 0.5 * (h_hi - h_lo)
        self.r_mid, self.r_amp = 0.5 * (r_lo + r_hi), 0.5 * (r_hi - r_lo)
        self.breathe_w = 2.0 * math.pi * args_cli.breathe
        self.dip_height = args_cli.dip_height
        # Hard floor on the commanded height. 0.0203 is the cube half-extent,
        # and the 0.058 on top covers the worst-case undershoot the action noise
        # drives past the floor -- measured at ~15 mm, so this keeps the open
        # fingers ~20 mm clear of the cube top even on a bad noise spike.
        # Tilting the tool swings the lower fingertip down by roughly
        # finger_reach * sin(tilt); the tilt is reined in while committing, so
        # budget for that reduced angle on top of the flat-gripper margin.
        tilt_drop = 0.045 * math.sin(min(args_cli.tilt_max, args_cli.tilt_amp * 2.0) * args_cli.dip_radius_scale)
        self.z_floor = max(0.0203 + 0.058 + tilt_drop, 0.85 * self.dip_height)
        self.dip_radius_scale = args_cli.dip_radius_scale
        self.yaw_hold = args_cli.yaw_hold
        self.yaw_amp = args_cli.yaw_amp
        self.yaw_drift = args_cli.yaw_drift
        self.tilt_amp = args_cli.tilt_amp
        self.tilt_max = args_cli.tilt_max
        self.tilt_spin = args_cli.tilt_spin
        self.rot_tau = max(1e-3, args_cli.rot_tau)

        self.explore_drift = args_cli.explore_drift
        self.explore_tau = max(1e-3, args_cli.explore_tau)
        self.act_noise = args_cli.act_noise
        self.rot_noise = args_cli.rot_noise
        self.grip_twitch = args_cli.grip_twitch

        # Same control constants as StackSM, so the motion reads as the same robot.
        self.kp = 3.0 * args_cli.speed
        self.kr = 4.0 * args_cli.speed
        self.dpos_clamp = 0.60
        self.drot_clamp = 1.20
        self.action_alpha = 0.35

        self.theta = torch.zeros(num_envs, device=device)
        self.omega = torch.zeros(num_envs, device=device)
        self.breathe_phase = torch.zeros(num_envs, 2, device=device)
        self.drift = torch.zeros(num_envs, 3, device=device)
        # Slow wander on the wrist: one scalar for yaw, two for the tilt vector
        # (its length is how far off vertical, its direction which way).
        self.yaw_w = torch.zeros(num_envs, device=device)
        self.tilt_w = torch.zeros(num_envs, 2, device=device)
        self.tilt_psi = torch.zeros(num_envs, device=device)

        self.att = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.att_timer = torch.zeros(num_envs, device=device)
        self.hunt_time = torch.zeros(num_envs, device=device)
        self.h_commit = torch.full((num_envs,), self.h_mid, device=device)
        self.gripper = torch.ones(num_envs, device=device)

        self.randomize(torch.arange(num_envs, device=device))

        self.prev_action = torch.zeros(num_envs, 7, device=device)
        self.prev_action[:, 6] = 1.0
        self.last_target = torch.zeros(num_envs, 3, device=device)
        self.last_tilt = torch.zeros(num_envs, device=device)

    def _sample_hunt_time(self, n: int) -> torch.Tensor:
        lo, hi = args_cli.attempt_every
        return lo + (hi - lo) * torch.rand(n, device=self.dev)

    def randomize(self, ids):
        """Fresh orbit phase, rate detune, breathing phases and attempt clock."""
        n = ids.numel()
        if n == 0:
            return
        self.theta[ids] = 2.0 * math.pi * torch.rand(n, device=self.dev)
        self.omega[ids] = args_cli.hunt_rate * (0.85 + 0.30 * torch.rand(n, device=self.dev))
        self.breathe_phase[ids] = 2.0 * math.pi * torch.rand(n, 2, device=self.dev)
        self.drift[ids] = 0.0
        self.yaw_w[ids] = 0.0
        self.tilt_w[ids] = 0.0
        self.tilt_psi[ids] = 2.0 * math.pi * torch.rand(n, device=self.dev)
        self.att[ids] = A.HUNT
        self.att_timer[ids] = 0.0
        self.hunt_time[ids] = self._sample_hunt_time(n)
        self.gripper[ids] = 1.0

    def reset_idx(self, ids):
        self.prev_action[ids] = 0.0
        self.prev_action[ids, 6] = 1.0
        self.randomize(ids)

    def _advance_attempts(self, hunt_h):
        """HUNT -> DIP -> FUMBLE -> RETREAT -> HUNT, on per-state timers."""
        self.att_timer += self.dt
        att, t = self.att, self.att_timer

        if args_cli.no_attempts:
            done = torch.zeros_like(t, dtype=torch.bool)
        else:
            done = (att == A.HUNT) & (t >= self.hunt_time)
        done |= (att == A.DIP) & (t >= args_cli.dip_time)
        done |= (att == A.FUMBLE) & (t >= args_cli.fumble_time)
        done |= (att == A.RETREAT) & (t >= args_cli.retreat_time)

        if done.any():
            ids = done.nonzero(as_tuple=False).squeeze(-1)
            self.att[ids] = (self.att[ids] + 1) % 4
            self.att_timer[ids] = 0.0
            # Latch the height we are leaving, so the dip/retreat ramps start
            # from where the arm actually is rather than stepping.
            entering_dip = ids[self.att[ids] == A.DIP]
            if entering_dip.numel() > 0:
                self.h_commit[entering_dip] = hunt_h[entering_dip]
            back_to_hunt = ids[self.att[ids] == A.HUNT]
            if back_to_hunt.numel() > 0:
                self.hunt_time[back_to_hunt] = self._sample_hunt_time(back_to_hunt.numel())

    @staticmethod
    def _smoothstep(u):
        u = torch.clamp(u, 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    def compute(self, ee_pos, ee_quat, center):
        self.global_time += self.dt
        self.theta = self.theta + self.omega * self.dt

        th = self.theta
        cos_t, sin_t = torch.cos(th), torch.sin(th)
        wb, t = self.breathe_w, self.global_time
        ph_r, ph_h = self.breathe_phase.unbind(-1)

        radius = self.r_mid + self.r_amp * torch.sin(wb * t + ph_r)
        hunt_h = self.h_mid + self.h_amp * torch.sin(0.7 * wb * t + ph_h)

        self._advance_attempts(hunt_h)

        # Ornstein-Uhlenbeck wander of the search centre. Exponential decay
        # toward zero plus a fresh kick each step gives drift that is correlated
        # over ~explore_tau seconds instead of frame-independent hash.
        if self.explore_drift > 0.0:
            decay = math.exp(-self.dt / self.explore_tau)
            kick = self.explore_drift * math.sqrt(1.0 - decay * decay)
            self.drift = self.drift * decay + kick * torch.randn_like(self.drift)

        # Same OU process on the wrist, so the gripper opening keeps swinging
        # around and tipping off vertical instead of staring straight down.
        r_decay = math.exp(-self.dt / self.rot_tau)
        r_kick = math.sqrt(1.0 - r_decay * r_decay)
        if self.yaw_drift > 0.0:
            self.yaw_w = self.yaw_w * r_decay + self.yaw_drift * r_kick * torch.randn_like(self.yaw_w)
        if self.tilt_amp > 0.0:
            self.tilt_w = self.tilt_w * r_decay + self.tilt_amp * r_kick * torch.randn_like(self.tilt_w)
        self.tilt_psi = self.tilt_psi + self.tilt_spin * self.dt

        # Height and orbit tightness are ramped with a smoothstep rather than
        # switched. A stepped target would kick the EMA-smoothed controller into
        # a big overshoot -- which, at these heights, plants the tip on the table.
        is_dip = self.att == A.DIP
        is_fumble = self.att == A.FUMBLE
        is_retreat = self.att == A.RETREAT
        dip_u = self._smoothstep(self.att_timer / max(args_cli.dip_time, 1e-3))
        ret_u = self._smoothstep(self.att_timer / max(args_cli.retreat_time, 1e-3))
        dip_h = torch.full_like(hunt_h, self.dip_height)

        height = hunt_h.clone()
        height = torch.where(is_dip, self.h_commit + (dip_h - self.h_commit) * dip_u, height)
        height = torch.where(is_fumble, dip_h, height)
        height = torch.where(is_retreat, dip_h + (hunt_h - dip_h) * ret_u, height)

        one = torch.ones_like(radius)
        rs = torch.full_like(radius, self.dip_radius_scale)
        r_scale = one.clone()
        r_scale = torch.where(is_dip, one + (rs - one) * dip_u, r_scale)
        r_scale = torch.where(is_fumble, rs, r_scale)
        r_scale = torch.where(is_retreat, rs + (one - rs) * ret_u, r_scale)
        radius = radius * r_scale
        # Rein the wander in too while committing -- it reads as the policy
        # finally being confident, and it keeps the fingers off the cube.
        drift = self.drift * r_scale.unsqueeze(-1)

        target = torch.empty_like(ee_pos)
        target[:, 0] = center[:, 0] + radius * cos_t + drift[:, 0]
        target[:, 1] = center[:, 1] + radius * sin_t + drift[:, 1]
        target[:, 2] = center[:, 2] + height + drift[:, 2]
        # The policy is stuck *short* of the grasp -- never let noise or drift
        # push the tip low enough to actually knock the cube around.
        z_min = center[:, 2] + self.z_floor
        target[:, 2] = torch.clamp(target[:, 2], min=z_min)
        self.last_target = target

        delta_pos = self.kp * (target - ee_pos)
        if self.act_noise > 0.0:
            delta_pos = delta_pos + torch.randn_like(delta_pos) * self.act_noise
        # Hard guard: once the tip is at or under the floor, no downward command
        # gets through, whatever the noise says. Overshoot on the ramp plus a
        # noise spike is otherwise enough to reach the table.
        below = ee_pos[:, 2] <= z_min
        delta_pos[:, 2] = torch.where(below, torch.clamp(delta_pos[:, 2], min=0.0), delta_pos[:, 2])
        delta_pos = torch.clamp(delta_pos, -self.dpos_clamp, self.dpos_clamp)

        # Wrist yaw: fixed offset + orbit sway + slow wander.
        yaw_cmd = self.yaw_hold + self.yaw_amp * sin_t + self.yaw_w * r_scale
        des_quat = _ee_quat_from_yaw(yaw_cmd)

        # Tip the tool off vertical. The wander gives the magnitude, tilt_psi
        # sweeps the direction, so the gripper axis cones around instead of
        # rocking in a single plane. Capped, and reined in while committing so
        # the lower fingertip stays clear of the cube.
        if self.tilt_amp > 0.0:
            tilt_mag = torch.norm(self.tilt_w, dim=-1) * r_scale
            tilt_mag = torch.clamp(tilt_mag, max=self.tilt_max)
            psi = self.tilt_psi + torch.atan2(self.tilt_w[:, 1], self.tilt_w[:, 0])
            axis = torch.stack((torch.cos(psi), torch.sin(psi), torch.zeros_like(psi)), dim=-1)
            tilt_q = math_utils.quat_from_angle_axis(tilt_mag, axis)
            des_quat = math_utils.quat_mul(tilt_q, des_quat)
            self.last_tilt = tilt_mag
        quat_err = math_utils.quat_mul(des_quat, math_utils.quat_conjugate(ee_quat))
        quat_err = torch.where(quat_err[:, 0:1] < 0, -quat_err, quat_err)
        axis_angle_err = math_utils.axis_angle_from_quat(quat_err)
        delta_rot = self.kr * axis_angle_err
        if self.rot_noise > 0.0:
            delta_rot = delta_rot + torch.randn_like(delta_rot) * self.rot_noise
        delta_rot = torch.clamp(delta_rot, -self.drot_clamp, self.drot_clamp)

        # Fingers: snap shut in the first half of FUMBLE and pop straight back
        # open in the second -- a grasp that closes on nothing. While hunting
        # they twitch at random, the way an un-converged policy dithers on the
        # gripper channel.
        if self.grip_twitch > 0.0:
            flip = (torch.rand(self.N, device=self.dev) < self.grip_twitch * self.dt) & (self.att == A.HUNT)
            self.gripper = torch.where(flip, -self.gripper, self.gripper)
        self.gripper = torch.where(is_dip | is_retreat, torch.ones_like(self.gripper), self.gripper)
        first_half = self.att_timer < (0.5 * args_cli.fumble_time)
        closed, opened = -torch.ones_like(self.gripper), torch.ones_like(self.gripper)
        gripper = torch.where(is_fumble, torch.where(first_half, closed, opened), self.gripper)

        actions = torch.cat([delta_pos, delta_rot, gripper.unsqueeze(-1)], dim=-1)
        a = self.action_alpha
        actions[:, :6] = a * actions[:, :6] + (1.0 - a) * self.prev_action[:, :6]
        # Re-apply the floor guard after smoothing: the EMA carries downward
        # momentum from earlier steps, which is what actually punches through.
        actions[:, 2] = torch.where(below, torch.clamp(actions[:, 2], min=0.0), actions[:, 2])
        self.prev_action = actions.clone()
        return actions


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    if args_cli.seed is not None:
        torch.manual_seed(args_cli.seed)

    task = "Isaac-Stack-Cube-Franka-IK-Rel-v0"
    env_cfg = parse_env_cfg(task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric)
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

    cube_colors = {"cube_1": (0.0, 0.233, 1.0), "cube_2": (1.0, 0.0, 0.0), "cube_3": (1.0, 1.0, 0.0)}
    for cube_name, color in cube_colors.items():
        getattr(env_cfg.scene, cube_name).spawn.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=0.45)

    # Background: the "sky" in the render is the scene dome light, so its color
    # is the background color -- and, unavoidably, the ambient tint on the
    # robots too. --key_light adds a white distant light to win the tint back.
    if args_cli.bg_color is not None:
        rgb = resolve_bg_color(args_cli.bg_color)
        if args_cli.bg_color[0].strip().lower() == "black" and len(args_cli.bg_color) == 1:
            # Killing the dome intensity would also kill the lighting; hiding it
            # from primary rays blacks out the sky only.
            env_cfg.scene.light.spawn.visible_in_primary_ray = False
        else:
            env_cfg.scene.light.spawn.color = rgb
        print(f"[INFO] Background: {args_cli.bg_color} -> rgb {tuple(round(c, 3) for c in rgb)}", flush=True)
    if args_cli.bg_intensity is not None:
        env_cfg.scene.light.spawn.intensity = args_cli.bg_intensity
    if args_cli.key_light > 0.0:
        from isaaclab.assets import AssetBaseCfg
        env_cfg.scene.key_light = AssetBaseCfg(
            prim_path="/World/key_light",
            # Tilted ~25 deg off vertical so the arms get some shading instead of
            # a flat top-down wash.
            init_state=AssetBaseCfg.InitialStateCfg(rot=(0.976, 0.0, 0.216, 0.0)),
            spawn=sim_utils.DistantLightCfg(color=(1.0, 1.0, 1.0), intensity=args_cli.key_light),
        )
        print(f"[INFO] Key light: white distant light at intensity {args_cli.key_light}", flush=True)

    if hasattr(env_cfg, "terminations"):
        if hasattr(env_cfg.terminations, "success"):
            env_cfg.terminations.success = None
        for term_name in ["cube_1_dropping", "cube_2_dropping", "cube_3_dropping"]:
            if hasattr(env_cfg.terminations, term_name):
                setattr(env_cfg.terminations, term_name, None)

    print(f"[INFO] Stage HOVER (stuck at grasp) | Task: {task} | num_envs: {args_cli.num_envs}", flush=True)
    print(f"[INFO] Hunting {args_cli.target_cube} | height={args_cli.hunt_height} m radius={args_cli.hunt_radius} m "
          f"rate={args_cli.hunt_rate} rad/s", flush=True)
    print(f"[INFO] Attempts every {args_cli.attempt_every} s down to {args_cli.dip_height} m "
          f"| drift={args_cli.explore_drift} m tau={args_cli.explore_tau} s act_noise={args_cli.act_noise}"
          + (" | attempts DISABLED" if args_cli.no_attempts else ""), flush=True)
    recorder = None
    if args_cli.video:
        env = gym.make(task, cfg=env_cfg, render_mode="rgb_array")
        recorder = StreamingVideoWriter(args_cli.video_folder, video_capture_fps, args_cli.video_fps)
    else:
        env = gym.make(task, cfg=env_cfg)

    obs, info = env.reset()
    sm = StuckGraspSM(dt=env_cfg.sim.dt * env_cfg.decimation, num_envs=env.unwrapped.num_envs,
                      device=env.unwrapped.device, debug_env_logs=args_cli.debug_env_logs)

    step = 0
    try:
        while simulation_app.is_running():
            with torch.inference_mode():
                ee_frame = env.unwrapped.scene["ee_frame"]
                origins = env.unwrapped.scene.env_origins
                ee_pos = ee_frame.data.target_pos_w[..., 0, :].clone() - origins
                ee_quat = ee_frame.data.target_quat_w[..., 0, :].clone()
                center = env.unwrapped.scene[args_cli.target_cube].data.root_pos_w - origins

                actions = sm.compute(ee_pos, ee_quat, center)
                obs, rew, terminated, truncated, info = env.step(actions)
                if recorder is not None:
                    recorder.write(env.render())

                # Nothing is ever grasped, so the only safety net needed is a cube
                # somehow ending up off the table.
                c1_pos = env.unwrapped.scene["cube_1"].data.root_pos_w - origins
                c2_pos = env.unwrapped.scene["cube_2"].data.root_pos_w - origins
                c3_pos = env.unwrapped.scene["cube_3"].data.root_pos_w - origins
                reset_mask = (c1_pos[:, 2] < 0.01) | (c2_pos[:, 2] < 0.01) | (c3_pos[:, 2] < 0.01)

                if reset_mask.any():
                    reset_ids = reset_mask.nonzero(as_tuple=False).squeeze(-1)
                    env.unwrapped._reset_idx(reset_ids)
                    sm.reset_idx(reset_ids)
                    print(f"[{step:5d}] manual-reset: {format_env_ids(reset_ids)}", flush=True)

                dones = terminated | truncated
                if dones.any():
                    done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
                    sm.reset_idx(done_ids)

                step += 1
                if step == 1 or step % 100 == 0:
                    names = [ATTEMPT_NAMES[a] for a in sm.att.tolist()[:6]]
                    drift = torch.norm(sm.drift, dim=-1).tolist()[:6]
                    tilt = torch.rad2deg(sm.last_tilt).tolist()[:6]
                    print(f"[{step:5d}] t={sm.global_time:.1f}s | Stage HOVER (stuck) | "
                          f"{names} drift={[round(v, 3) for v in drift]} tilt={[round(v) for v in tilt]}deg", flush=True)

                if args_cli.video and step >= args_cli.video_length:
                    print(f"[{step:5d}] Video length reached.", flush=True)
                    break
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted -- finalising the video written so far.", flush=True)

    if recorder is not None:
        recorder.close()
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
