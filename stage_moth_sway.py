#!/usr/bin/env python3
"""
Stage MOTH SWAY — Elbow-driven pendulum arm swing.

3-minute continuous 2K take, no cuts, no picking, zero contact with table or cubes.

This is **joint-space** control, not IK. The motion is driven almost entirely by the
elbow joint (panda_joint4), swinging like a pendulum between an obtuse and an acute
elbow angle while the shoulder joints hold nearly still and the wrist stays locked at
a fixed flex.

  Initial pose   shoulder lifted forward and held; elbow obtuse (~140 deg human);
                 wrist flexed down; fingers held part-closed into a loose hook.
  Flexion        the forearm swings inward toward the body, elbow closing to an
                 acute angle (~60 deg human).
  Extension      the forearm swings back out to the initial pose.

Franka elbow convention: J4 = 0 is a straight arm, so the human-readable elbow angle
is 180 deg + J4_deg.  J4 = -0.70 rad -> 140 deg (obtuse, the rest pose)
                      J4 = -2.05 rad ->  63 deg (acute, fully flexed)

The fleet is never in step: each arm settles into the initial pose at its own moment,
starts swinging at a second, differently ordered moment, and swings on its own period.

Usage:
    conda activate env_isaaclab
    cd /home/truongnq/Desktop/3cube
    python stage_moth_sway.py --num_envs 4 $(cat cam_args_2.txt)
    python stage_moth_sway.py --num_envs 4 --no-video
    python stage_moth_sway.py --num_envs 4 --decimation 2 $(cat cam_args_2.txt)   # true 50 fps
"""

"""Launch Omniverse first."""

import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Stage MOTH SWAY: elbow-driven pendulum arm swing in joint space.")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--video", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--video_length", type=int, default=0, help="Steps to record (derived from --video_seconds when that is > 0).")
parser.add_argument("--video_seconds", type=float, default=180.0,
                    help="Target recorded video duration in seconds (3 min = 180s); overrides --video_length when > 0.")
parser.add_argument("--video_folder", type=str, default="videos/stage_moth_sway")
parser.add_argument("--video_fps", type=int, default=60)
parser.add_argument("--video_width", type=int, default=2048)
parser.add_argument("--video_height", type=int, default=1080)
parser.add_argument("--cam_eye", type=float, nargs=3, default=[6.394, 5.831, 3.054], metavar=("X", "Y", "Z"),
                    help="Override recording camera eye position.")
parser.add_argument("--cam_lookat", type=float, nargs=3, default=[5.174, 4.642, 2.006], metavar=("X", "Y", "Z"),
                    help="Override recording camera look-at target.")
parser.add_argument("--cam_origin", type=str, default="world", choices=["world", "env"],
                    help="Frame of reference for --cam_eye/--cam_lookat.")
parser.add_argument("--decimation", type=int, default=0,
                    help="Override env decimation. 0 keeps the env default (5 -> 20 Hz control, 20 fps capture). "
                         "2 gives 50 Hz control and a real 50 fps capture.")

# -- Initial pose, in joint space (radians) --
parser.add_argument("--j1", type=float, default=0.0, help="Base pan. 0 faces the table.")
parser.add_argument("--shoulder", type=float, default=0.20,
                    help="Shoulder lift (J2). Leans the upper arm forward so that flexing the elbow carries the "
                         "forearm inward toward the body. A literal 45 deg (0.785) leaves the elbow only ~-1.20 rad "
                         "of flexion before the hand reaches the table, so the default trades shoulder lift for the "
                         "full elbow range. --elbow_flex is auto-limited to whatever this allows; see ELBOW_FLOOR_TABLE.")
parser.add_argument("--j3", type=float, default=0.0, help="Upper-arm roll. Held fixed.")
parser.add_argument("--elbow_ext", type=float, default=-0.70,
                    help="Elbow (J4) at full extension -- the initial pose. -0.70 rad = 140 deg human elbow (obtuse).")
parser.add_argument("--elbow_flex", type=float, default=-2.00,
                    help="Elbow (J4) at full flexion. -2.00 rad = 65 deg human elbow (acute).")
parser.add_argument("--j5", type=float, default=0.0, help="Forearm roll. Locked.")
parser.add_argument("--wrist", type=float, default=1.90,
                    help="Wrist bend (J6), locked at a fixed flex so the hand hangs toward the palm side.")
parser.add_argument("--j7", type=float, default=0.785, help="Wrist roll. Locked.")
parser.add_argument("--finger_gap", type=float, default=0.018,
                    help="Finger opening in metres (max 0.04). Part-closed gives the loose, hooked, holding-nothing hand.")

# -- Sympathetic motion on the joints that are 'almost' fixed --
parser.add_argument("--shoulder_sway", type=float, default=0.04,
                    help="How far the shoulder gives with the swing, in radians. Small: the shoulder is nearly fixed.")
parser.add_argument("--wrist_follow", type=float, default=0.16,
                    help="Extra wrist flexion at the inward end of the swing, in radians. Reads as the hand "
                         "flopping a little with the momentum.")
parser.add_argument("--follow_lag", type=float, default=0.28,
                    help="Seconds the shoulder and wrist lag behind the elbow. This lag is what makes the swing "
                         "look like a limb rather than a linkage.")

# -- Swing timing --
parser.add_argument("--period_min", type=float, default=2.5, help="Shortest swing period in seconds (fastest arm).")
parser.add_argument("--period_max", type=float, default=4.5, help="Longest swing period in seconds (slowest arm).")
parser.add_argument("--harmonic", type=float, default=0.10,
                    help="Second-harmonic weight on the swing. A touch of it keeps the pendulum off a pure metronome.")

# -- Onset choreography: when each arm reaches (a) the initial pose and (b) the swing --
parser.add_argument("--pose_first", type=float, default=1.0,
                    help="Seconds before the first arm leaves its reset pose for the initial pose.")
parser.add_argument("--pose_stagger", type=float, default=3.0,
                    help="Seconds between successive arms taking up the initial pose.")
parser.add_argument("--pose_ramp", type=float, default=5.0,
                    help="Seconds for an arm to move from its reset pose into the initial pose.")
parser.add_argument("--swing_first", type=float, default=20.0,
                    help="Seconds before the first arm starts swinging.")
parser.add_argument("--swing_stagger", type=float, default=0.0,
                    help="Seconds between successive arms starting to swing. 0 = auto, so the spread fills "
                         "--swing_spread_frac of the take regardless of --num_envs.")
parser.add_argument("--swing_spread_frac", type=float, default=0.40,
                    help="Fraction of the take over which the swing spreads through the fleet.")
parser.add_argument("--swing_ramp", type=float, default=8.0,
                    help="Seconds for an arm's swing to grow from a still hold to full amplitude.")

parser.add_argument("--seed", type=int, default=42, help="Seed for the per-arm periods, phases and onset order.")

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
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG

# Leaning the shoulder forward and flexing the elbow both drive the hand down, so the
# two trade off against each other: past a point the hand goes through the table. This
# table is measured, not derived -- (J2, J4) was swept in the sim and the lowest point
# of the hand read off; each row is the most-negative J4 at which the hand still clears
# the table by ~0.20 m. The relation steepens with J2, so interpolate rather than fit a
# line. Rotating the base (J1) does not help: the table's long axis runs along y, so the
# arm stays over it at every pan angle.
ELBOW_FLOOR_TABLE = [
    (-0.20, -2.45),
    (0.00, -2.32),
    (0.20, -2.10),
    (0.40, -1.88),
    (0.60, -1.55),
    (0.785, -1.20),
]


def elbow_floor(shoulder_peak: float) -> float:
    """Most-negative J4 that keeps the hand clear of the table at this shoulder lift."""
    if shoulder_peak <= ELBOW_FLOOR_TABLE[0][0]:
        return ELBOW_FLOOR_TABLE[0][1]
    for (j2a, j4a), (j2b, j4b) in zip(ELBOW_FLOOR_TABLE, ELBOW_FLOOR_TABLE[1:]):
        if shoulder_peak <= j2b:
            w = (shoulder_peak - j2a) / (j2b - j2a)
            return j4a + w * (j4b - j4a)
    return ELBOW_FLOOR_TABLE[-1][1]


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


def smoothstep(x: torch.Tensor) -> torch.Tensor:
    x = torch.clamp(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def human_elbow_deg(j4: float) -> float:
    """Franka J4 -> the elbow angle a person would describe (180 deg = straight arm)."""
    return 180.0 + math.degrees(j4)


# -- Elbow pendulum controller ---------------------------------------------

class ElbowSwingSM:
    """Joint-space pendulum on the elbow, with everything else held or nearly held.

    Two independently staggered blends drive every arm:

      beta  0 -> 1   reset pose  ->  the initial pose
      gamma 0 -> 1   held still  ->  full-amplitude swing

    Both onset schedules are permuted differently across environments and every arm
    swings on its own period, so the fleet is never in step.
    """

    N_ARM = 7

    def __init__(self, dt: float, num_envs: int, device: torch.device, take_seconds: float):
        self.dt = dt
        self.N = num_envs
        self.dev = device
        self.global_time = 0.0

        self.pose_ramp = max(1e-3, args_cli.pose_ramp)
        self.swing_ramp = max(1e-3, args_cli.swing_ramp)
        self.follow_lag = args_cli.follow_lag
        self.shoulder_sway = args_cli.shoulder_sway
        self.wrist_follow = args_cli.wrist_follow
        self.harmonic = args_cli.harmonic

        # -- The pose the swing is anchored to -----------------------------
        self.j1 = args_cli.j1
        self.j2 = args_cli.shoulder
        self.j3 = args_cli.j3
        self.j5 = args_cli.j5
        self.j6 = args_cli.wrist
        self.j7 = args_cli.j7
        self.elbow_ext = args_cli.elbow_ext

        # The shoulder gives forward with the swing, so the floor is computed at the
        # most-forward shoulder angle, not the nominal one.
        floor = elbow_floor(self.j2 + self.shoulder_sway)
        self.elbow_flex = max(args_cli.elbow_flex, floor)
        self.elbow_clamped = self.elbow_flex > args_cli.elbow_flex + 1e-6
        self.elbow_floor = floor

        g = torch.Generator(device=device)
        g.manual_seed(args_cli.seed)
        g_cpu = torch.Generator()
        g_cpu.manual_seed(args_cli.seed + 1)

        def stratified(lo: float, hi: float) -> torch.Tensor:
            """Each arm gets its own band of the range, then the bands are shuffled.
            iid draws let two arms land on the same value, which is the sync to avoid."""
            edges = torch.linspace(lo, hi, num_envs + 1, device=device)
            u = torch.rand(num_envs, device=device, generator=g)
            vals = edges[:-1] + (0.2 + 0.6 * u) * (edges[1:] - edges[:-1])
            return vals[torch.randperm(num_envs, generator=g_cpu).to(device)]

        # -- Onset schedule ------------------------------------------------
        swing_stagger = args_cli.swing_stagger
        if swing_stagger <= 0.0:
            swing_stagger = (args_cli.swing_spread_frac * max(1.0, take_seconds)) / max(1, num_envs - 1)
        self.swing_stagger = swing_stagger

        slots = torch.arange(num_envs, device=device, dtype=torch.float32)
        perm_p = torch.randperm(num_envs, generator=g_cpu).to(device)
        perm_s = torch.randperm(num_envs, generator=g_cpu).to(device)
        self.t_pose = torch.empty(num_envs, device=device)
        self.t_pose[perm_p] = args_cli.pose_first + slots * args_cli.pose_stagger
        self.t_swing = torch.empty(num_envs, device=device)
        self.t_swing[perm_s] = args_cli.swing_first + slots * swing_stagger
        # An arm must have settled into the initial pose before it may start swinging.
        self.t_swing = torch.maximum(self.t_swing, self.t_pose + self.pose_ramp + 2.0)

        # -- Per-arm swing --------------------------------------------------
        periods = stratified(args_cli.period_min, args_cli.period_max)
        self.omega = 2.0 * math.pi / periods
        self.periods = periods
        self.phase = 2.0 * math.pi * torch.rand(num_envs, device=device, generator=g)
        # A little amplitude scatter so the arms differ in reach as well as in rhythm.
        self.amp_scale = 0.92 + 0.16 * torch.rand(num_envs, device=device, generator=g)

        # Reset pose is latched on the first step.
        self.q_rest = torch.zeros(num_envs, self.N_ARM, device=device)
        self.rest_latched = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def schedule_str(self) -> str:
        p = [round(v, 1) for v in self.t_pose.tolist()]
        s = [round(v, 1) for v in self.t_swing.tolist()]
        per = [round(v, 2) for v in self.periods.tolist()]
        return f"pose onsets {p} s | swing onsets {s} s | swing periods {per} s"

    def reset_idx(self, ids):
        self.rest_latched[ids] = False

    def compute(self, q_now: torch.Tensor):
        """q_now: (N, 7) current arm joint positions. Returns (N, 8) action."""
        self.global_time += self.dt
        t = self.global_time

        fresh = ~self.rest_latched
        if fresh.any():
            self.q_rest[fresh] = q_now[fresh]
            self.rest_latched[fresh] = True

        beta = smoothstep((t - self.t_pose) / self.pose_ramp)      # reset -> initial pose
        gamma = smoothstep((t - self.t_swing) / self.swing_ramp)   # still -> full swing

        # -- The pendulum ---------------------------------------------------
        # A raised cosine is the natural pendulum profile: it eases out of each
        # extreme and is fastest through the middle, which is what makes the swing
        # read as a limb rather than a linear interpolation between waypoints.
        def raised_cos(phi_shift: float) -> torch.Tensor:
            a = self.omega * (t - phi_shift) + self.phase
            base = 0.5 - 0.5 * torch.cos(a)
            return base + self.harmonic * 0.5 * (0.5 - 0.5 * torch.cos(2.0 * a))

        u = raised_cos(0.0) * gamma * self.amp_scale                # elbow, 0 = extended
        u_lag = raised_cos(self.follow_lag) * gamma * self.amp_scale  # shoulder + wrist follow

        q_des = torch.empty(self.N, self.N_ARM, device=self.dev)
        q_des[:, 0] = self.j1
        q_des[:, 1] = self.j2 + self.shoulder_sway * u_lag
        q_des[:, 2] = self.j3
        q_des[:, 3] = self.elbow_ext + u * (self.elbow_flex - self.elbow_ext)
        q_des[:, 4] = self.j5
        q_des[:, 5] = self.j6 + self.wrist_follow * u_lag
        q_des[:, 6] = self.j7

        # Rise out of the reset pose on this arm's own schedule.
        q_cmd = self.q_rest + beta.unsqueeze(-1) * (q_des - self.q_rest)

        # Fingers hold the part-closed hook for the whole take. Nothing is grasped:
        # +1 selects open_command_expr, which is set to --finger_gap.
        gripper = torch.ones(self.N, 1, device=self.dev)
        return torch.cat([q_cmd, gripper], dim=-1), beta, gamma


def phase_labels(beta: torch.Tensor, gamma: torch.Tensor, limit: int = 6) -> list[str]:
    out = []
    for b, gm in zip(beta.tolist()[:limit], gamma.tolist()[:limit]):
        if b <= 1e-3:
            out.append("RESET")
        elif b < 0.999:
            out.append(f"POSING {int(b * 100)}%")
        elif gm <= 1e-3:
            out.append("HOLD")
        elif gm < 0.999:
            out.append(f"STARTING {int(gm * 100)}%")
        else:
            out.append("SWING")
    return out


# -- Main --------------------------------------------------------------------

def main():
    if args_cli.seed is not None:
        torch.manual_seed(args_cli.seed)

    # The joint-position variant, not IK-Rel: the elbow is commanded directly.
    task = "Isaac-Stack-Cube-Franka-v0"
    env_cfg = parse_env_cfg(task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric)

    if args_cli.decimation > 0:
        env_cfg.decimation = args_cli.decimation
        env_cfg.sim.render_interval = args_cli.decimation

    env_cfg.episode_length_s = max(300.0, args_cli.video_seconds + 30.0)

    # Stiff PD. With the default gains the elbow sags up to 0.27 rad below the command,
    # which both breaks the pose and makes the swing look slack; at 400/80 the measured
    # tracking error is 0.000 rad, so the commanded angles are the angles you see.
    env_cfg.scene.robot = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    env_cfg.scene.robot.spawn.semantic_tags = [("class", "robot")]

    # Raw action == absolute joint position target, in radians.
    env_cfg.actions.arm_action.scale = 1.0
    env_cfg.actions.arm_action.use_default_offset = False
    env_cfg.actions.arm_action.offset = 0.0
    # Redefine "open" as a part-closed gap so the hand reads as a relaxed hook.
    gap = max(0.0, min(0.04, args_cli.finger_gap))
    env_cfg.actions.gripper_action.open_command_expr = {"panda_finger_.*": gap}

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

    # No cuts: nothing may terminate the episode mid-take.
    if hasattr(env_cfg, "terminations"):
        if hasattr(env_cfg.terminations, "success"):
            env_cfg.terminations.success = None
        for term_name in ["cube_1_dropping", "cube_2_dropping", "cube_3_dropping"]:
            if hasattr(env_cfg.terminations, term_name):
                setattr(env_cfg.terminations, term_name, None)

    control_dt = env_cfg.sim.dt * env_cfg.decimation

    print("======================================================================", flush=True)
    print(f"[INFO] Stage MOTH SWAY (elbow pendulum) | Task: {task} | num_envs: {args_cli.num_envs}", flush=True)
    print(f"[INFO] Take: {args_cli.video_seconds:.1f}s ({args_cli.video_length} steps) | "
          f"{args_cli.video_width}x{args_cli.video_height} | capture {video_capture_fps} fps -> {args_cli.video_fps} fps", flush=True)
    print(f"[INFO] Control: {1.0 / control_dt:.0f} Hz (decimation {env_cfg.decimation}) | finger gap {gap * 1000:.0f} mm", flush=True)
    print("======================================================================", flush=True)

    recorder = None
    if args_cli.video:
        env = gym.make(task, cfg=env_cfg, render_mode="rgb_array")
        recorder = StreamingVideoWriter(args_cli.video_folder, video_capture_fps, args_cli.video_fps)
        print(f"[INFO] Recording continuous 2K video to: {os.path.abspath(args_cli.video_folder)}", flush=True)
    else:
        env = gym.make(task, cfg=env_cfg)

    obs, info = env.reset()
    sm = ElbowSwingSM(dt=control_dt, num_envs=env.unwrapped.num_envs,
                      device=env.unwrapped.device, take_seconds=args_cli.video_seconds)

    print(f"[INFO] Elbow J4 {sm.elbow_ext:+.2f} -> {sm.elbow_flex:+.2f} rad "
          f"(human elbow {human_elbow_deg(sm.elbow_ext):.0f} deg -> {human_elbow_deg(sm.elbow_flex):.0f} deg) | "
          f"shoulder J2 {sm.j2:+.2f} | wrist J6 {sm.j6:+.2f}", flush=True)
    if sm.elbow_clamped:
        print(f"[WARN] --elbow_flex {args_cli.elbow_flex:+.2f} would put the hand through the table at "
              f"shoulder {sm.j2 + sm.shoulder_sway:+.2f}; limited to {sm.elbow_floor:+.2f}. "
              f"Lower --shoulder to flex further.", flush=True)
    print(f"[INFO] {sm.schedule_str()}", flush=True)

    robot = env.unwrapped.scene["robot"]
    step = 0
    try:
        while simulation_app.is_running():
            with torch.inference_mode():
                q_now = robot.data.joint_pos[:, :7].clone()
                actions, beta, gamma = sm.compute(q_now)
                obs, rew, terminated, truncated, info = env.step(actions)
                if recorder is not None:
                    recorder.write(env.render())

                dones = terminated | truncated
                if dones.any():
                    sm.reset_idx(dones.nonzero(as_tuple=False).squeeze(-1))

                step += 1
                if step == 1 or step % 100 == 0:
                    j4 = [round(v, 2) for v in robot.data.joint_pos[:6, 3].tolist()]
                    print(f"[{step:5d}] t={sm.global_time:6.1f}s | fleet: {phase_labels(beta, gamma)} | J4: {j4}", flush=True)

                # The take is the same length with or without recording.
                if args_cli.video_length > 0 and step >= args_cli.video_length:
                    print(f"[{step:5d}] Reached {args_cli.video_seconds}s. Take complete.", flush=True)
                    break

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted -- finalising the video written so far.", flush=True)
    if recorder is not None:
        recorder.close()
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
