#!/usr/bin/env python3
"""
Unstable Stacking — cubes are placed off-center so the tower collapses naturally.

No jitter: the arm moves cleanly, but each cube is set down with a deliberate
horizontal offset near the edge of the one below, so physics topples the stack.
Only stacks (no unstacking); after a collapse the env resets and tries again.

Usage:
    conda activate env_isaaclab
    cd /home/truongnq/Desktop/3cube
    python stage_unstable.py --num_envs 4
    python stage_unstable.py --num_envs 4 --no-video
    python stage_unstable.py --num_envs 4 --miss_scale 0.9   # more aggressive collapse
"""

"""Launch Omniverse first."""

import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Unstable stacking: off-center placement, natural collapse.")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--debug_env_logs", action="store_true", default=False)
parser.add_argument("--video", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--video_length", type=int, default=3000)
parser.add_argument("--video_seconds", type=float, default=120.0,
                    help="Target recorded video duration in seconds; overrides --video_length when > 0.")
parser.add_argument("--video_folder", type=str, default="videos/stage_unstable")
parser.add_argument("--miss_scale", type=float, default=0.7,
                    help="Off-center placement magnitude as a fraction of cube size. Higher = more unstable (~0.5 leans, ~0.9 topples hard).")
parser.add_argument("--video_fps", type=int, default=60)
parser.add_argument("--video_width", type=int, default=2048)
parser.add_argument("--video_height", type=int, default=1080)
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

import math, os, shutil, subprocess
import numpy as np
import gymnasium as gym
import torch
import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets.rigid_object.rigid_object_data import RigidObjectData
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg


class S:
    REST = 0; ABOVE_PICK = 1; DOWN_PICK = 2; GRASP = 3; LIFT = 4
    ABOVE_PLACE = 5; DOWN_PLACE = 6; RELEASE = 7; RETREAT = 8; NEXT = 9; DONE = 10

WAIT = {S.REST: 0.1, S.GRASP: 0.35, S.RELEASE: 0.2, S.DONE: 1.5}  # hold so the collapse is visible
STATE_NAMES = ["REST", "ABOVE_PICK", "DOWN_PICK", "GRASP", "LIFT",
               "ABOVE_PLACE", "DOWN_PLACE", "RELEASE", "RETREAT", "NEXT", "DONE"]
FLIP_QUAT = torch.tensor([0.0, 1.0, 0.0, 0.0])


def format_env_ids(env_ids, max_count=12):
    values = env_ids.detach().cpu().tolist() if isinstance(env_ids, torch.Tensor) else list(env_ids)
    shown = values[:max_count]
    suffix = "" if len(values) <= max_count else f"...(+{len(values) - max_count})"
    return f"{len(values)} envs {shown}{suffix}"

def natural_video_fps(env_cfg):
    return max(1, int(round(1.0 / (env_cfg.sim.dt * env_cfg.decimation))))

def ffmpeg_executable():
    exe = shutil.which("ffmpeg")
    if exe is not None: return exe
    try:
        import imageio_ffmpeg; return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception: return None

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


def yaw_from_quat(q):
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

def wrap_quarter(yaw):
    return ((yaw + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0

def _ee_quat_from_yaw(yaw):
    half = yaw * 0.5; c, s = torch.cos(half), torch.sin(half); zero = torch.zeros_like(c)
    return torch.stack((zero, c, s, zero), dim=-1)

def quat_conjugate(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack((w, -x, -y, -z), dim=-1)

def quat_rotate(q, v):
    w, x, y, z = q.unbind(-1); q_xyz = torch.stack((x, y, z), dim=-1)
    uv = torch.cross(q_xyz, v, dim=-1); uuv = torch.cross(q_xyz, uv, dim=-1)
    return v + 2.0 * (uv * w.unsqueeze(-1) + uuv)

def _angular_dist_mod_pi(a, b):
    d = (a - b + math.pi / 2.0) % math.pi - math.pi / 2.0
    return torch.abs(d)

def grasp_yaw_avoiding(pick_pos, pick_quat, obstacles_pos):
    cube_yaw = wrap_quarter(yaw_from_quat(pick_quat))
    dxy = obstacles_pos[..., :2] - pick_pos[:, None, :2]; d2 = (dxy * dxy).sum(dim=-1)
    nearest = d2.argmin(dim=-1); sel = nearest[:, None, None].expand(-1, 1, 2)
    nearest_xy = obstacles_pos[..., :2].gather(1, sel).squeeze(1)
    min_d = d2.gather(1, nearest[:, None]).squeeze(-1)
    diff = pick_pos[:, :2] - nearest_xy; pref_yaw = torch.atan2(diff[..., 1], diff[..., 0])
    cand1, cand2 = cube_yaw, cube_yaw + math.pi / 2.0
    use1 = _angular_dist_mod_pi(cand1, pref_yaw) <= _angular_dist_mod_pi(cand2, pref_yaw)
    chosen = torch.where(use1, cand1, cand2)
    return torch.where(min_d < 1.0e-6, cube_yaw, chosen)

def desired_ee_quat_aligned_with_cube(pick_pos, pick_quat, obstacles_pos):
    return _ee_quat_from_yaw(grasp_yaw_avoiding(pick_pos, pick_quat, obstacles_pos))


class StackSM:
    """Unstable stacking: clean motion, off-center placement, natural collapse."""

    def __init__(self, dt, num_envs, device, debug_env_logs=False, miss_scale=0.7):
        self.dt, self.N, self.dev, self.debug_env_logs = dt, num_envs, device, debug_env_logs
        self.miss_scale = miss_scale
        self.global_time = 0.0
        self.state = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.timer = torch.zeros(num_envs, device=device)
        self.phase = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.phase_timer = torch.zeros(num_envs, device=device)
        self.saved_pick_pos = torch.zeros(num_envs, 3, device=device)
        self.saved_pick_quat = FLIP_QUAT.to(device).unsqueeze(0).expand(num_envs, -1).clone()
        self.c2_init = torch.zeros(num_envs, 3, device=device)
        self.c3_init = torch.zeros(num_envs, 3, device=device)
        self.c2_init_q = torch.zeros(num_envs, 4, device=device); self.c2_init_q[:, 0] = 1.0
        self.c3_init_q = torch.zeros(num_envs, 4, device=device); self.c3_init_q[:, 0] = 1.0
        self.init_saved = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.grasp_offset_yaw = torch.zeros(num_envs, device=device)
        self.grasp_offset_pos = torch.zeros(num_envs, 3, device=device)
        self.kp, self.kr = 3.0, 4.0
        self.dpos_clamp, self.drot_clamp = 0.60, 1.20
        self.action_alpha = 0.35
        self.dist_th_tight, self.dist_th_loose, self.rot_th = 0.012, 0.05, 0.15
        self.hover, self.cube_h, self.place_margin = 0.14, 0.045, 0.006
        self.slow_speed_scale = 0.4
        self.prev_action = torch.zeros(num_envs, 7, device=device); self.prev_action[:, 6] = 1.0
        # Latched horizontal "misplacement" offset (world xy) for the cube being placed
        # in the current phase. Set fresh each phase so each cube lands off-center.
        self.miss_offset = torch.zeros(num_envs, 3, device=device)

    def _gen_miss(self, ids):
        """Draw a random horizontal off-center offset for the cube being placed.

        Magnitude grows with phase so the upper cube overhangs further → the
        tower's centre of mass leaves the support footprint and it topples.
        """
        if isinstance(ids, torch.Tensor):
            n = ids.numel()
        else:
            ids = torch.as_tensor(ids, device=self.dev); n = ids.numel()
        if n == 0:
            return
        ang = torch.rand(n, device=self.dev) * (2.0 * math.pi)
        # phase 0 (red on blue): 0.55×, phase 1 (green on red): 1.0× → top is the most unstable.
        fac = 0.55 + 0.45 * self.phase[ids].float()
        mag = self.miss_scale * self.cube_h * fac
        self.miss_offset[ids, 0] = torch.cos(ang) * mag
        self.miss_offset[ids, 1] = torch.sin(ang) * mag
        self.miss_offset[ids, 2] = 0.0

    def reset_idx(self, ids):
        self.state[ids] = S.REST; self.timer[ids] = 0.0; self.phase[ids] = 0; self.phase_timer[ids] = 0.0
        self.saved_pick_pos[ids] = 0.0; self.saved_pick_quat[ids] = FLIP_QUAT.to(self.dev)
        self.prev_action[ids] = 0.0; self.prev_action[ids, 6] = 1.0
        self.init_saved[ids] = False; self.grasp_offset_yaw[ids] = 0.0; self.grasp_offset_pos[ids] = 0.0
        self.miss_offset[ids] = 0.0; self._gen_miss(ids)  # phase 0 offset for the fresh episode

    def compute(self, ee_pos, ee_quat, c1, c2, c3, c1_q, c2_q, c3_q):
        self.global_time += self.dt; self.phase_timer += self.dt
        for i in range(self.N):
            if not self.init_saved[i]:
                self.c2_init[i] = c2[i].clone(); self.c3_init[i] = c3[i].clone()
                self.c2_init_q[i] = c2_q[i].clone(); self.c3_init_q[i] = c3_q[i].clone()
                self.init_saved[i] = True

        is_ph0 = (self.phase == 0).unsqueeze(-1); is_ph1 = (self.phase == 1).unsqueeze(-1)
        is_ph2 = (self.phase == 2).unsqueeze(-1); is_ph3 = (self.phase == 3).unsqueeze(-1)
        pick = is_ph0.float()*c2 + is_ph1.float()*c3 + is_ph2.float()*c3 + is_ph3.float()*c2
        place = is_ph0.float()*c1 + is_ph1.float()*c2 + is_ph2.float()*self.c3_init + is_ph3.float()*self.c2_init
        pick_q = is_ph0.float()*c2_q + is_ph1.float()*c3_q + is_ph2.float()*c3_q + is_ph3.float()*c2_q
        ch_add = (is_ph0.float() + is_ph1.float()).squeeze(-1) * self.cube_h
        is_c2_pick = ((self.phase == 0)|(self.phase == 3)).unsqueeze(-1).unsqueeze(-1)
        obstacles = torch.where(is_c2_pick, torch.stack((c1, c3), dim=1), torch.stack((c1, c2), dim=1))
        place_q = is_ph0.float()*c1_q + is_ph1.float()*c2_q + is_ph2.float()*self.c3_init_q + is_ph3.float()*self.c2_init_q

        pick_des_quat = desired_ee_quat_aligned_with_cube(pick, pick_q, obstacles)
        place_des_quat = _ee_quat_from_yaw(yaw_from_quat(place_q) + self.grasp_offset_yaw)
        is_pick_state = (self.state < S.GRASP).unsqueeze(-1)
        is_lift_state = ((self.state >= S.GRASP) & (self.state < S.ABOVE_PLACE)).unsqueeze(-1)
        des_quat = torch.where(is_pick_state, pick_des_quat, torch.where(is_lift_state, self.saved_pick_quat, place_des_quat))
        offset_world_all = quat_rotate(des_quat, self.grasp_offset_pos)

        target = ee_pos.clone(); gripper = torch.ones(self.N, device=self.dev)
        for i in range(self.N):
            s = self.state[i].item(); ph = self.phase[i].item()
            if ph >= 2 and s != S.DONE: self.state[i] = S.DONE; self.timer[i] = 0.0; s = S.DONE
            p, t, ch, off_w = pick[i], place[i], ch_add[i].item(), offset_world_all[i]
            # Deliberate off-center placement: shifts the carried cube horizontally
            # near the edge of the one below so the stack topples on release.
            miss_w = self.miss_offset[i]
            if s == S.REST: target[i] = ee_pos[i]
            elif s == S.ABOVE_PICK: target[i] = torch.tensor([p[0], p[1], p[2]+self.hover], device=self.dev)
            elif s == S.DOWN_PICK: target[i] = p.clone()
            elif s == S.GRASP: target[i] = self.saved_pick_pos[i]; gripper[i] = -1.0
            elif s == S.LIFT: target[i] = self.saved_pick_pos[i].clone(); target[i, 2] += self.hover; gripper[i] = -1.0
            elif s == S.ABOVE_PLACE: target[i] = torch.tensor([t[0], t[1], t[2]+self.hover+ch], device=self.dev)+off_w+miss_w; gripper[i] = -1.0
            elif s == S.DOWN_PLACE: target[i] = torch.tensor([t[0], t[1], t[2]+ch+self.place_margin], device=self.dev)+off_w+miss_w; gripper[i] = -1.0
            elif s == S.RELEASE: target[i] = torch.tensor([t[0], t[1], t[2]+ch+self.place_margin], device=self.dev)+off_w+miss_w
            elif s == S.RETREAT: target[i] = torch.tensor([t[0], t[1], t[2]+self.hover+ch], device=self.dev)+off_w+miss_w
            elif s == S.DONE: target[i] = ee_pos[i]

        delta_pos = self.kp * (target - ee_pos)
        delta_pos = torch.clamp(delta_pos, -self.dpos_clamp, self.dpos_clamp)
        slow_mask = (self.state == S.DOWN_PICK) | (self.state == S.DOWN_PLACE) | (self.state == S.RELEASE)
        speed_scale = (1.0 - slow_mask.float() * (1.0 - self.slow_speed_scale)).unsqueeze(-1)
        delta_pos = delta_pos * speed_scale

        quat_err = math_utils.quat_mul(des_quat, math_utils.quat_conjugate(ee_quat))
        quat_err = torch.where(quat_err[:, 0:1] < 0, -quat_err, quat_err)
        axis_angle_err = math_utils.axis_angle_from_quat(quat_err)
        delta_rot = self.kr * axis_angle_err
        delta_rot = torch.clamp(delta_rot, -self.drot_clamp, self.drot_clamp)
        delta_rot = delta_rot * speed_scale

        # ── No jitter here: the failure comes from off-center placement, not noise. ──

        dist = torch.norm(target - ee_pos, dim=-1); rot_err_norm = torch.norm(axis_angle_err, dim=-1)
        self.timer += self.dt
        LOOSE_POS_ONLY = {S.LIFT, S.RETREAT}; LOOSE_WITH_ROT = {S.ABOVE_PICK, S.ABOVE_PLACE}; TIGHT_BOTH = {S.DOWN_PICK, S.DOWN_PLACE}
        for i in range(self.N):
            s, d, r, t = self.state[i].item(), dist[i].item(), rot_err_norm[i].item(), self.timer[i].item()
            advance = False
            if s == S.REST: advance = (t >= WAIT[S.REST])
            elif s in LOOSE_POS_ONLY: advance = d < self.dist_th_loose
            elif s in LOOSE_WITH_ROT: advance = (d < self.dist_th_loose) and (r < self.rot_th)
            elif s in TIGHT_BOTH: advance = (d < self.dist_th_tight) and (r < self.rot_th)
            elif s == S.GRASP: advance = (t >= WAIT[S.GRASP])
            elif s == S.RELEASE: advance = (t >= WAIT[S.RELEASE])
            elif s == S.NEXT: advance = True
            elif s == S.DONE: advance = False
            if advance:
                if s == S.DOWN_PICK:
                    ph = self.phase[i].item()
                    pick_cube = c2[i] if ph in (0, 3) else c3[i]
                    pick_cube_q = c2_q[i] if ph in (0, 3) else c3_q[i]
                    self.saved_pick_pos[i] = ee_pos[i].clone(); self.saved_pick_quat[i] = des_quat[i].clone()
                    self.grasp_offset_yaw[i] = yaw_from_quat(des_quat[i].unsqueeze(0)).item() - yaw_from_quat(pick_cube_q.unsqueeze(0)).item()
                    offset_world = ee_pos[i] - pick_cube
                    self.grasp_offset_pos[i] = quat_rotate(quat_conjugate(des_quat[i].unsqueeze(0)), offset_world.unsqueeze(0)).squeeze(0)
                    self.state[i] = S.GRASP
                elif s == S.NEXT:
                    ph = self.phase[i].item()
                    # Only two stacking phases (red on blue, green on red); then hold and reset.
                    if ph < 1:
                        self.phase[i] = ph+1; self.phase_timer[i] = 0.0; self.state[i] = S.REST
                        self._gen_miss(torch.tensor([i], device=self.dev))  # offset for the next cube
                    else: self.phase[i] = 2; self.phase_timer[i] = 0.0; self.state[i] = S.DONE
                    self.timer[i] = 0.0
                elif s == S.RETREAT: self.state[i] = S.NEXT; self.timer[i] = 0.0
                else: self.state[i] = s+1; self.timer[i] = 0.0

        actions = torch.cat([delta_pos, delta_rot, gripper.unsqueeze(-1)], dim=-1)
        a = self.action_alpha
        actions[:, :6] = a * actions[:, :6] + (1.0-a) * self.prev_action[:, :6]
        self.prev_action = actions.clone()
        return actions

    def force_reset_mask(self):
        return (self.state == S.DONE) & (self.timer >= WAIT[S.DONE])

    def check_cube_lost(self, ee_pos, c2_pos, c3_pos):
        is_ph0 = (self.phase == 0).unsqueeze(-1); is_ph1 = (self.phase == 1).unsqueeze(-1)
        is_ph2 = (self.phase == 2).unsqueeze(-1); is_ph3 = (self.phase == 3).unsqueeze(-1)
        tcp = is_ph0.float()*c2_pos + is_ph1.float()*c3_pos + is_ph2.float()*c3_pos + is_ph3.float()*c2_pos
        is_carry = (self.state == S.LIFT)|(self.state == S.ABOVE_PLACE)|(self.state == S.DOWN_PLACE)
        return is_carry & (torch.norm(ee_pos - tcp, dim=-1) > 0.08)

    def check_phase_timeout(self):
        return (self.phase < 2) & (self.phase_timer > 12.0)


def main():
    task = "Isaac-Stack-Cube-Franka-IK-Rel-v0"
    env_cfg = parse_env_cfg(task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric)
    env_cfg.episode_length_s = 150.0
    if args_cli.video: env_cfg.viewer.resolution = (args_cli.video_width, args_cli.video_height)
    if args_cli.cam_origin is not None:
        env_cfg.viewer.origin_type = args_cli.cam_origin
    if args_cli.cam_eye is not None:
        env_cfg.viewer.eye = tuple(args_cli.cam_eye)
    if args_cli.cam_lookat is not None:
        env_cfg.viewer.lookat = tuple(args_cli.cam_lookat)
    video_capture_fps = natural_video_fps(env_cfg)
    if args_cli.video_seconds > 0:
        args_cli.video_length = int(round(args_cli.video_seconds * video_capture_fps))
    for name, color in {"cube_1": (0.0,0.233,1.0), "cube_2": (1.0,0.0,0.0), "cube_3": (1.0,1.0,0.0)}.items():
        getattr(env_cfg.scene, name).spawn.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=0.45)
    if hasattr(env_cfg, "terminations"):
        if hasattr(env_cfg.terminations, "success"): env_cfg.terminations.success = None
        for tn in ["cube_1_dropping","cube_2_dropping","cube_3_dropping"]:
            if hasattr(env_cfg.terminations, tn): setattr(env_cfg.terminations, tn, None)

    print(f"[INFO] UNSTABLE STACKING (collapse) | Task: {task} | num_envs: {args_cli.num_envs} | miss_scale={args_cli.miss_scale}", flush=True)
    recorder = None
    if args_cli.video:
        env = gym.make(task, cfg=env_cfg, render_mode="rgb_array")
        recorder = StreamingVideoWriter(args_cli.video_folder, video_capture_fps, args_cli.video_fps)
    else:
        env = gym.make(task, cfg=env_cfg)
    obs, info = env.reset()
    sm = StackSM(dt=env_cfg.sim.dt*env_cfg.decimation, num_envs=env.unwrapped.num_envs, device=env.unwrapped.device, debug_env_logs=args_cli.debug_env_logs, miss_scale=args_cli.miss_scale)

    step = 0
    try:
        while simulation_app.is_running():
            with torch.inference_mode():
                ee_frame = env.unwrapped.scene["ee_frame"]
                ee_pos = ee_frame.data.target_pos_w[..., 0, :].clone() - env.unwrapped.scene.env_origins
                ee_quat = ee_frame.data.target_quat_w[..., 0, :].clone()
                c1 = env.unwrapped.scene["cube_1"]; c2 = env.unwrapped.scene["cube_2"]; c3 = env.unwrapped.scene["cube_3"]
                origins = env.unwrapped.scene.env_origins
                c1_pos, c2_pos, c3_pos = c1.data.root_pos_w-origins, c2.data.root_pos_w-origins, c3.data.root_pos_w-origins
                c1_q, c2_q, c3_q = c1.data.root_quat_w, c2.data.root_quat_w, c3.data.root_quat_w
                actions = sm.compute(ee_pos, ee_quat, c1_pos, c2_pos, c3_pos, c1_q, c2_q, c3_q)
                obs, rew, terminated, truncated, info = env.step(actions)
                if recorder is not None:
                    recorder.write(env.render())

                cube_dropped = (c1_pos[:,2]<0.01)|(c2_pos[:,2]<0.01)|(c3_pos[:,2]<0.01)
                cube_lost = sm.check_cube_lost(ee_pos, c2_pos, c3_pos)
                phase_timeout = sm.check_phase_timeout()
                # While holding in DONE, let the collapse play out fully — only the
                # timed force-reset ends it, so cubes toppling don't cut the shot short.
                not_done = (sm.state != S.DONE)
                reset_mask = ((cube_dropped | cube_lost | phase_timeout) & not_done) | sm.force_reset_mask()
                if reset_mask.any():
                    reset_ids = reset_mask.nonzero(as_tuple=False).squeeze(-1)
                    env.unwrapped._reset_idx(reset_ids); sm.reset_idx(reset_ids)
                    print(f"[{step:5d}] manual-reset: {format_env_ids(reset_ids)}", flush=True)
                dones = terminated | truncated
                if dones.any(): sm.reset_idx(dones.nonzero(as_tuple=False).squeeze(-1))
                step += 1
                if step == 1 or step % 100 == 0:
                    print(f"[{step:5d}] t={sm.global_time:.1f}s | UNSTABLE STACKING | states={[STATE_NAMES[s] for s in sm.state.tolist()]} ph={sm.phase.tolist()}", flush=True)
                if args_cli.video and step >= args_cli.video_length: break
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted -- finalising the video written so far.", flush=True)
    if recorder is not None:
        recorder.close()
    env.close()

if __name__ == "__main__":
    main()
    simulation_app.close()
