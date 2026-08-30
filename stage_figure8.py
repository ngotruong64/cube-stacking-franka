#!/usr/bin/env python3
"""
Stage FIGURE-8 — Fast elbow-driven figure eight, wandering, with a hard-working wrist.

3-minute continuous 2K take, no cuts, no picking, zero contact with table or cubes.

Joint-space control, not IK. Every arm draws a large figure eight in the air in front
of it, roughly 0.6 m wide by 0.45 m tall, about one loop every two seconds, while the
wrist cones and twists on its own faster cycle. The whole fleet is drawing within the
first few seconds -- no arm stands around waiting for its entrance.

  Horizontal   base pan (J1), once per loop -- the left-right sway.
  Vertical     ELBOW (J4) twice per loop, with the shoulder (J2) assisting in
               ANTI-PHASE: at this pose opening the elbow raises the hand while
               lifting the shoulder lowers it, so the two must move opposite ways
               to add up instead of cancelling.

  --swing forward turns the figure a quarter turn into the arm's own sagittal plane:
  the base holds still and the hand reaches out and draws back instead of wiping side
  to side. There the shoulder and elbow have to carry BOTH axes together, so the two
  directions -- straight out, straight up -- are measured by differentiating the FK at
  the anchor pose and inverting the 2x2, not hard-coded. Reaching costs about 0.28 m
  of hand travel per radian against 0.97 for lifting, so a fore-aft eight is roughly
  half the size of a lateral one on the same speed budget.
  Wrist        J6 (bend) and J7 (roll) a quarter cycle apart cone the hand around
               its own axis; J5 twists the forearm on the same cycle.

  One axis at double the other's rate, both crossing zero together, is what makes a
  figure eight rather than an oval.

NOTHING REPEATS

  A fixed Lissajous loops identically forever, which reads as a machine playing back
  a recording. Three layers break that up, all deterministic given --seed:

  wander   Each arm's loop rate, size, and centre drift continuously, driven by a sum
           of slow sines at incommensurate frequencies -- so the pattern never comes
           back around. The eight speeds up and slows, breathes bigger and smaller,
           and slides around in space. Phase is INTEGRATED (theta += omega*dt) rather
           than computed as omega*t, so a drifting rate never jumps the hand.
  tremor   Temporally correlated noise: white noise through a one-pole low-pass at
           --noise_hz, so it shakes rather than buzzes. Weighted per joint, heaviest
           at the wrist where a tremor reads as a tremor.
  jitter   Per-step white noise on top, the repo's usual failure-injection shape.

  Both noise layers cost joint speed, and that cost is taken out of the wave's speed
  budget in quadrature (the noise and the wave are independent, so their peaks add as
  sqrt(a^2 + b^2), not a + b). Crank --noise and the eight gets smaller to pay for it.
  That coupling is the point: the arm never commands more speed than it has.

HOW THE AMPLITUDES ARE CHOSEN

  Not by hand. Every driven joint is given an "effort": the fraction of its rated
  Franka speed it may spend. The amplitude falls out of the waveform and the period:

      amplitude = effort * v_limit / (omega_max * max|dwaveform/dtheta|)

  omega_max, not omega -- the budget is drawn against the fastest the wander can push
  the rate, so the arm stays inside its speed limit even at the top of the drift.

  Amplitudes are then capped by the joint position limits, and finally by a forward
  kinematics preflight that traces the whole reachable set -- every phase of the eight
  against every phase of the wrist cone, plus the drift and noise bounds -- and shrinks
  the shape until the hand clears the table by --min_height everywhere. The FK is the
  Craig/modified-DH chain for the Panda, checked against the documented ready pose
  (0.307, 0.000, 0.487 m).

Usage:
    conda activate env_isaaclab
    cd /home/truongnq/Desktop/3cube
    python stage_figure8.py --num_envs 4 $(cat cam_args_2.txt)
    python stage_figure8.py --num_envs 4 --no-video
    python stage_figure8.py --num_envs 4 --swing forward       # reach out and draw back, base still
    python stage_figure8.py --num_envs 64 --video_seconds 20 $(cat cam_args_5.txt) \
        --video_folder videos/stage_figure8_cam5
    python stage_figure8.py --num_envs 4 --wander 0 --noise 0 --jitter 0  # clean machine
    python stage_figure8.py --num_envs 4 --vel_limit_scale 1.6          # past the real limits
    python stage_figure8.py --num_envs 4 --upright --wrist_rate 3       # a written "8"
"""

"""Launch Omniverse first."""

import argparse
from isaaclab.app import AppLauncher

# Background presets: dome-light colors in linear 0-1 RGB. Ported from
# stage_hover.py so the two stages take the same flags and mean the same thing.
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

parser = argparse.ArgumentParser(description="Stage FIGURE-8: fast elbow-driven figure eight, wandering, with a twirling wrist.")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--video", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--video_length", type=int, default=0, help="Steps to record (derived from --video_seconds when that is > 0).")
parser.add_argument("--video_seconds", type=float, default=180.0,
                    help="Target recorded video duration in seconds (3 min = 180s); overrides --video_length when > 0.")
parser.add_argument("--video_folder", type=str, default="videos/stage_figure8")
parser.add_argument("--video_fps", type=int, default=60)
parser.add_argument("--video_width", type=int, default=2048)
parser.add_argument("--video_height", type=int, default=1080)
parser.add_argument("--cam_eye", type=float, nargs=3, default=[6.334, 5.955, 2.707], metavar=("X", "Y", "Z"),
                    help="Override recording camera eye position.")
parser.add_argument("--cam_lookat", type=float, nargs=3, default=[5.098, 4.671, 1.799], metavar=("X", "Y", "Z"),
                    help="Override recording camera look-at target.")
parser.add_argument("--cam_origin", type=str, default="world", choices=["world", "env"],
                    help="Frame of reference for --cam_eye/--cam_lookat.")
parser.add_argument("--decimation", type=int, default=2,
                    help="Env decimation. At this speed the default 5 (20 Hz) visibly stairsteps the wrist and turns "
                         "the tremor into a strobe; 2 gives 50 Hz control and a real 50 fps capture. 0 keeps the default.")

# -- The pose the eight is drawn around (radians) --
parser.add_argument("--j1", type=float, default=0.0, help="Base pan at the centre of the eight. 0 faces the table.")
parser.add_argument("--shoulder", type=float, default=None,
                    help="Shoulder lift (J2) at the centre, and the height dial: it is what sets how high the hand "
                         "carries. 0.15 puts the fingertips 0.45 m above the table, 0.35 puts them at 0.32 m, 0 "
                         "raises them to 0.55 m. Default depends on --swing: 0.15 for the figure eights, which need "
                         "the height for the elbow to swing in, and 0.35 for the push, which does not and so can "
                         "work lower. Lifting the shoulder further costs the elbow its swing room, so --min_height "
                         "has to come down with it or the preflight will shrink the motion to keep the clearance.")
parser.add_argument("--j3", type=float, default=0.0, help="Upper-arm roll at the centre. The counter-roll swings around this.")
parser.add_argument("--elbow", type=float, default=-1.60,
                    help="Elbow (J4) at the centre of its swing. -1.60 rad = 88 deg human elbow, mid-range, so the "
                         "elbow has room to open and close hard in both directions.")
parser.add_argument("--j5", type=float, default=0.0, help="Forearm roll at the centre of the twist.")
parser.add_argument("--wrist", type=float, default=1.90,
                    help="Wrist bend (J6) at the centre of the cone, so the hand carries forward rather than hanging.")
parser.add_argument("--j7", type=float, default=0.0, help="Wrist roll at the centre of the cone.")
parser.add_argument("--bg_color", type=str, nargs="+", default=None, metavar="COLOR",
                    help="Background (dome-light) color: a preset name, a #rrggbb hex, or three 0-1 floats. "
                         "Presets: " + ", ".join(sorted(BG_PRESETS)) + ". 'black' hides the sky instead of "
                         "dimming the light, so the scene stays lit.")
parser.add_argument("--bg_intensity", type=float, default=None,
                    help="Dome-light intensity (stock env uses 3000). Lower = darker sky and darker scene.")
parser.add_argument("--key_light", type=float, default=0.0,
                    help="Add a white distant key light of this intensity. Use with a saturated --bg_color to keep "
                         "the robots neutrally lit instead of tinted by the dome.")
parser.add_argument("--finger_gap", type=float, default=0.018,
                    help="Finger opening in metres (max 0.04). Part-closed gives a loose, hooked, holding-nothing hand.")

# -- Effort: the share of each joint's rated speed to spend. This is the size dial. --
parser.add_argument("--pan_effort", type=float, default=0.90, help="J1 sway, as a fraction of its rated speed. Sets the width.")
parser.add_argument("--elbow_effort", type=float, default=1.00, help="J4, the joint that carries the eight. Sets the height. 1.0 spends its whole rated speed; the noise's share comes out of this, so the eight is smaller when the tremor is louder.")
parser.add_argument("--shoulder_effort", type=float, default=0.30, help="J2, assisting the elbow in anti-phase.")
parser.add_argument("--wrist_effort", type=float, default=1.00, help="J6 bend and J7 roll -- the cone.")
parser.add_argument("--twist_effort", type=float, default=1.00, help="J5 forearm roll -- the twist inside the cone.")
parser.add_argument("--vel_limit_scale", type=float, default=1.0,
                    help="Multiplies the rated joint speeds the budget is drawn against, AND the sim's actuator "
                         "velocity ceiling, so the arm can actually deliver it. 1.0 stays inside real Panda limits; "
                         "1.5-2.0 buys a bigger, faster figure at the cost of physical plausibility.")

# -- Randomness: drift and noise --
parser.add_argument("--wander", type=float, default=0.40,
                    help="How far the motion drifts from its nominal loop, 0 to ~1. Scales all four drifts at once: "
                         "rate +-30%%, size -40%%, and a slow slide of the elbow/shoulder/wrist centres. 0 = a fixed, "
                         "endlessly repeating Lissajous.")
parser.add_argument("--wander_hz_min", type=float, default=0.03, help="Slowest drift frequency, Hz. Long, lazy changes.")
parser.add_argument("--wander_hz_max", type=float, default=0.16, help="Fastest drift frequency, Hz.")
parser.add_argument("--noise", type=float, default=0.045,
                    help="Tremor: standard deviation in radians of low-passed noise on the joint targets, at the "
                         "wrist. Other joints are weighted down (see NOISE_WEIGHT). Costs joint speed, taken out of "
                         "the wave budget, so a big tremor buys itself a smaller eight.")
parser.add_argument("--noise_hz", type=float, default=0.8,
                    help="Corner frequency of the tremor's low-pass, Hz. Low = a slow wobble, high = a fast shiver "
                         "and a much bigger speed bill: the cost scales with frequency, so a slow wobble is "
                         "much cheaper per visible millimetre than a fast shiver.")
parser.add_argument("--jitter", type=float, default=0.0015,
                    help="Per-step white noise on the joint targets, in radians. Uncorrelated frame to frame, so it "
                         "reads as electrical noise rather than a shake. Expensive per radian: it costs speed at the "
                         "control rate, not at --noise_hz.")

# -- Shape --
parser.add_argument("--swing", type=str, default="lateral", choices=["lateral", "forward", "push"],
                    help="Which vertical plane the eight is drawn in. 'lateral' sways the arm left and right on the "
                         "base pan -- the wide, sweeping look. 'forward' swings it toward and away from the table "
                         "instead, reaching out and drawing back, with the base held still: the eight lies in the "
                         "arm's own sagittal plane and reads as a nod or a row rather than a wipe. 'push' drops the "
                         "figure entirely and keeps only that fore-aft axis -- one clean sine, the hand travelling "
                         "straight out and straight back at a steady height. Nothing to trace means the whole speed "
                         "budget goes into the one direction, so the push is about twice the reach of the eight's.")
parser.add_argument("--aspect", type=float, default=1.5,
                    help="forward swing only: depth-to-height ratio of the eight. 1.5 is a wide lying figure; 1.0 is "
                         "square; below 1 it stands up. Approximate, not exact -- the wrist cone and the elbow snap "
                         "both add a little height on top of the two axes, so the drawn figure comes out around 15%% "
                         "flatter than asked. Lateral swing takes its proportions from --pan_effort against "
                         "--elbow_effort instead.")
parser.add_argument("--reach_tilt", type=float, default=18.0,
                    help="push only: degrees above horizontal that the hand travels as the arm unfolds. 0 slides it "
                         "dead level, which reads as the arm sliding a box across the table; 15-25 lets it rise a "
                         "little as it straightens, which is what makes the motion read as the arm extending and "
                         "curling rather than translating. Above ~35 the elbow spends its swing lifting instead of "
                         "reaching and the arm looks like it is pointing, not reaching.")
parser.add_argument("--amplitude", type=float, default=None,
                    help="Final scale on the shape amplitudes, after the speed budget and the table preflight have "
                         "both had their say. 1.0 is as far as the arm is allowed to go; lower just asks for less. "
                         "Default 0.90 for the push and 1.0 for the figure eights. Above 1.0 the arm would exceed what the "
                         "budget and the preflight allowed, so a wider reach than 1.0 wants a longer --period_min/"
                         "--period_max instead: the same peak speed spread over a longer stroke. "
                         "Scaling down is always safe: it can only increase the clearance the preflight guaranteed.")
parser.add_argument("--upright", action="store_true", default=False,
                    help="Stand the eight on end (a written '8') instead of lying it on its side. Swaps which axis "
                         "runs at double rate: the elbow then sways and the pan carries the lobes.")
parser.add_argument("--elbow_snap", type=float, default=0.15,
                    help="Second harmonic on the elbow, giving it a sharper flick out of each extreme instead of a "
                         "pure sine. Costs amplitude: the harmonic raises peak speed, so the velocity budget pays "
                         "for it by swinging less far. 0 = smooth.")
parser.add_argument("--counter_roll", type=float, default=0.20,
                    help="Fraction of the pan fed back into J3 in the opposite direction, so the hand keeps facing "
                         "forward instead of being dragged around by the base. Higher keeps the hand square to "
                         "camera but narrows the eight. 0 turns it off.")
parser.add_argument("--wrist_rate", type=float, default=2.0,
                    help="Wrist cone cycles per figure eight. Higher is busier but, on the same speed budget, "
                         "proportionally smaller. Fractional values (2.5) stop the wrist repeating itself.")
parser.add_argument("--min_height", type=float, default=None,
                    help="Metres the fingertips must stay above the robot's mounting plane -- the table top -- "
                         "anywhere in the reachable set, drift and noise included. The FK preflight shrinks the "
                         "motion until it holds. Default 0.20 for the figure eights and 0.13 for the push, which "
                         "carries the hand lower on purpose; below the anchor pose's own clearance the preflight can "
                         "only shrink the wave, not the drifting centre, so it strangles the motion instead.")

# -- Loop timing --
parser.add_argument("--period_min", type=float, default=1.8, help="Fastest arm's nominal time for one full eight, in seconds.")
parser.add_argument("--period_max", type=float, default=2.6, help="Slowest arm's nominal time for one full eight, in seconds.")

# -- Onset: keep it short, the take is about the fleet at full tilt --
parser.add_argument("--pose_first", type=float, default=0.0, help="Seconds before the first arm leaves its reset pose.")
parser.add_argument("--pose_ramp", type=float, default=1.0,
                    help="Seconds to move from the reset pose into the anchor pose. This cannot be zero -- the arms "
                         "spawn in the Franka rest pose and snapping to the anchor would be a step input -- but it is "
                         "kept short so the take opens with the fleet already moving.")
parser.add_argument("--draw_ramp", type=float, default=1.0, help="Seconds for an arm's eight to grow to full size once it is in pose.")
parser.add_argument("--draw_first", type=float, default=0.0, help="Seconds before the first arm starts drawing.")
parser.add_argument("--start_spread", type=float, default=0.0,
                    help="Seconds across which the fleet enters, pose and draw alike. 0 starts every arm together, "
                         "which is what you want for a short take; a second or two staggers the entrances.")

parser.add_argument("--speed", type=float, default=0.7,
                    help="Time dilation for the whole take. 0.7 runs everything at 70%% of the rate -- loops, wrist, "
                         "wander and tremor alike -- while the eight keeps the SAME size. It has to scale the efforts "
                         "as well as the periods to do that: amplitude is effort/omega, so scaling only the period "
                         "would slow the arm down and inflate the figure by 1/speed instead. --speed 1.0 is the "
                         "full-tilt pace: every driven joint at its rated limit.")

parser.add_argument("--seed", type=int, default=42, help="Seed for the per-arm periods, phases, drifts and onset order.")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# The push travels horizontally, so it does not spend height on a vertical axis and
# can sit lower than an eight of the same reach.
if args_cli.shoulder is None:
    args_cli.shoulder = 0.45 if args_cli.swing == "push" else 0.15
if args_cli.amplitude is None:
    args_cli.amplitude = 0.90 if args_cli.swing == "push" else 1.0
if args_cli.min_height is None:
    args_cli.min_height = 0.13 if args_cli.swing == "push" else 0.20

# Snapshot before the dilation rewrites them, so the params file can show both what
# was asked for and what the run actually used.
ARGS_BEFORE_SPEED = dict(vars(args_cli))

# -- Time dilation. Applied to the parsed args so everything downstream, the speed
# budget included, simply sees a slower machine. Periods stretch, every rate shrinks,
# and the efforts shrink with them so the amplitudes come out unchanged.
if args_cli.speed != 1.0:
    _s = max(1e-3, args_cli.speed)
    args_cli.period_min /= _s
    args_cli.period_max /= _s
    for _f in ("pan_effort", "elbow_effort", "shoulder_effort", "wrist_effort", "twist_effort"):
        setattr(args_cli, _f, getattr(args_cli, _f) * _s)
    args_cli.noise_hz *= _s
    args_cli.wander_hz_min *= _s
    args_cli.wander_hz_max *= _s
    # Jitter is white noise at the control rate, so it has no rate to dilate. Its
    # amplitude is scaled instead, which is what keeps its speed cost proportional.
    args_cli.jitter *= _s

if args_cli.video:
    args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything else."""

import math
import os
import sys
import shutil
import subprocess
import datetime
import numpy as np
import gymnasium as gym
import torch
import isaaclab.sim as sim_utils
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG

# Franka Panda, from the datasheet. Position limits (rad), rated joint speeds (rad/s).
Q_LO = [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973]
Q_HI = [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973]
V_LIM = [2.175, 2.175, 2.175, 2.175, 2.610, 2.610, 2.610]

# Noise is not spread evenly. A radian of shake at the shoulder throws the whole arm
# across the frame; the same radian at the wrist reads as a hand trembling. So the
# tremor is weighted toward the far end of the chain.
NOISE_WEIGHT = [0.35, 0.35, 0.35, 0.60, 1.00, 1.00, 1.00]

# How far each joint's centre is allowed to slide, per unit of --wander (rad). J1 and
# J3 are left out: sliding the pan centre would walk the whole eight sideways out of
# frame, and J3 is slaved to the pan.
CENTRE_DRIFT = [0.0, 0.10, 0.0, 0.15, 0.0, 0.20, 0.25]

DRIFT_RATE = 0.30    # per unit --wander: how far the loop rate may drift, fractional
DRIFT_SIZE = 0.40    # per unit --wander: how far the eight may shrink, fractional
N_DRIFT_SINES = 3    # sines summed per drift channel. Three is enough to stop it reading as a sine.
NOISE_PEAK = 2.5     # sigmas the noise is clamped at, and the peak the speed budget reserves for
N_TREMOR_SINES = 4   # sines summed per joint to make the tremor
TREMOR_SPREAD = 0.4  # tremor frequencies land in (1 +- this) * --noise_hz
DRIFT_GAIN = 1.4     # opens the drift up toward its +-1 clamp; higher just clips more

# Modified (Craig) DH for the Panda: row i is (a_{i-1}, d_i, alpha_{i-1}).
PANDA_MDH = [
    (0.0, 0.333, 0.0),
    (0.0, 0.0, -math.pi / 2),
    (0.0, 0.316, math.pi / 2),
    (0.0825, 0.0, math.pi / 2),
    (-0.0825, 0.384, -math.pi / 2),
    (0.0, 0.0, math.pi / 2),
    (0.088, 0.0, math.pi / 2),
]
D_FLANGE = 0.107   # link 7 frame -> flange
D_TCP = 0.1034     # flange -> panda_hand_tcp, between the fingertips


def _dh_transform(a: float, d: float, alpha: float, theta: torch.Tensor) -> torch.Tensor:
    """Craig convention: T = Rx(alpha) Tx(a) Rz(theta) Tz(d). theta: (S,) -> (S,4,4)."""
    S = theta.shape[0]
    ca, sa = math.cos(alpha), math.sin(alpha)
    ct, st = torch.cos(theta), torch.sin(theta)
    M = torch.zeros(S, 4, 4, dtype=theta.dtype, device=theta.device)
    M[:, 0, 0], M[:, 0, 1], M[:, 0, 3] = ct, -st, a
    M[:, 1, 0], M[:, 1, 1], M[:, 1, 2], M[:, 1, 3] = st * ca, ct * ca, -sa, -d * sa
    M[:, 2, 0], M[:, 2, 1], M[:, 2, 2], M[:, 2, 3] = st * sa, ct * sa, ca, d * ca
    M[:, 3, 3] = 1.0
    return M


def fk_tcp(q: torch.Tensor) -> torch.Tensor:
    """Fingertip position in the robot base frame. q: (S,7) -> (S,3).

    Base z = 0 is the mounting plane, which in this task is the table top the cubes
    sit on, so the z it returns is directly the clearance above the table.
    """
    S = q.shape[0]
    M = torch.eye(4, dtype=q.dtype, device=q.device).expand(S, 4, 4).clone()
    for i, (a, d, alpha) in enumerate(PANDA_MDH):
        M = M @ _dh_transform(a, d, alpha, q[:, i])
    zero = torch.zeros(S, dtype=q.dtype, device=q.device)
    M = M @ _dh_transform(0.0, D_FLANGE, 0.0, zero)
    M = M @ _dh_transform(0.0, D_TCP, 0.0, zero)
    return M[:, :3, 3]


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


DILATED = ("period_min", "period_max", "pan_effort", "elbow_effort", "shoulder_effort",
           "wrist_effort", "twist_effort", "noise_hz", "wander_hz_min", "wander_hz_max", "jitter")

PARAM_GROUPS = [
    ("Motion", ["swing", "upright", "speed", "amplitude", "aspect", "reach_tilt", "wrist_rate",
                "elbow_snap", "counter_roll", "period_min", "period_max"]),
    ("Anchor pose (rad)", ["j1", "shoulder", "j3", "elbow", "j5", "wrist", "j7", "finger_gap"]),
    ("Speed budget", ["pan_effort", "elbow_effort", "shoulder_effort", "wrist_effort", "twist_effort",
                      "vel_limit_scale", "min_height"]),
    ("Randomness", ["wander", "wander_hz_min", "wander_hz_max", "noise", "noise_hz", "jitter", "seed"]),
    ("Onset", ["pose_first", "pose_ramp", "draw_first", "draw_ramp", "start_spread"]),
    ("Look", ["bg_color", "bg_intensity", "key_light"]),
    ("Capture", ["num_envs", "video_seconds", "video_fps", "video_width", "video_height",
                 "decimation", "cam_origin", "cam_eye", "cam_lookat", "video_folder"]),
]


def write_params_file(sm, hand_z: float, task: str, num_envs: int, capture_fps: int,
                      control_dt: float, decimation: int, path: str) -> str:
    """Drop a plain-text record of the run next to the video it describes.

    Every number a take depends on lives in argparse defaults that shift as the script
    is tuned, so a video on its own is not reproducible a week later. Both the typed
    and the effective value are written for anything --speed rewrites: seeing
    'period_min 1.8 -> 2.571' is the difference between a reader understanding the run
    and thinking the default changed.
    """
    a = vars(args_cli)
    out = ["stage_figure8.py -- run parameters",
           f"written           {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
           f"command           {' '.join(sys.argv)}",
           "",
           f"task              {task}",
           f"envs              {num_envs}",
           f"video             {a['video_width']}x{a['video_height']}, {a['video_seconds']:.0f} s, "
           f"captured {capture_fps} fps -> encoded {a['video_fps']} fps",
           f"control           {1.0 / control_dt:.0f} Hz (decimation {decimation})",
           f"fingertips        {hand_z:.3f} m above the table at the anchor pose",
           ""]
    if args_cli.speed != 1.0:
        out += [f"NOTE: --speed {args_cli.speed:.2f} rewrote the periods, efforts and noise rates below.",
                "      'typed -> effective' shows both; anything without an arrow was not dilated.", ""]
    for title, keys in PARAM_GROUPS:
        out.append(f"[{title}]")
        for k in keys:
            if k not in a:
                continue
            v = a[k]
            was = ARGS_BEFORE_SPEED.get(k)
            if k in DILATED and args_cli.speed != 1.0 and was is not None and was != v:
                out.append(f"  {k:<18} {was} -> {v:.4g}")
            else:
                out.append(f"  {k:<18} {v}")
        out.append("")
    out.append("[Derived]")
    out += [f"  {line}" for line in sm.report()]
    out.append("")
    text = "\n".join(out) + "\n"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as fh:
        fh.write(text)
    return text


def smoothstep(x: torch.Tensor) -> torch.Tensor:
    x = torch.clamp(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def human_elbow_deg(j4: float) -> float:
    """Franka J4 -> the elbow angle a person would describe (180 deg = straight arm)."""
    return 180.0 + math.degrees(j4)


# -- Figure-eight controller -------------------------------------------------

class Figure8SM:
    """Elbow-carried Lissajous, drifting and shaking, sized by a joint-speed budget.

    Two staggered blends bring each arm in, both over a few seconds only:

      beta  0 -> 1   reset pose  ->  the anchor pose at the centre of the eight
      gamma 0 -> 1   held still  ->  full-size eight and full wrist twirl
    """

    N_ARM = 7
    SAMPLES = 256    # samples of one loop, for the speed budget and the FK preflight
    PHI = 16         # wrist-phase offsets swept at each of those samples
    N_CH = 6         # drift channels: rate, size, and four joint centres

    def __init__(self, dt: float, num_envs: int, device: torch.device):
        self.dt = dt
        self.N = num_envs
        self.dev = device
        self.global_time = 0.0

        self.pose_ramp = max(1e-3, args_cli.pose_ramp)
        self.draw_ramp = max(1e-3, args_cli.draw_ramp)
        self.counter_roll = args_cli.counter_roll
        self.wrist_rate = args_cli.wrist_rate
        self.snap = args_cli.elbow_snap
        self.wander = max(0.0, args_cli.wander)

        self.base = torch.tensor(
            [args_cli.j1, args_cli.shoulder, args_cli.j3, args_cli.elbow,
             args_cli.j5, args_cli.wrist, args_cli.j7], device=device)
        self.q_lo = torch.tensor(Q_LO, device=device).unsqueeze(0)
        self.q_hi = torch.tensor(Q_HI, device=device).unsqueeze(0)

        # Which joint runs at which multiple of the loop. The eight's two axes: 1x on
        # one, 2x on the other. --upright swaps them, so the elbow becomes the sway
        # and the pan carries the lobes.
        slow, fast = (2.0, 1.0) if args_cli.upright else (1.0, 2.0)
        self.slow, self.fast = slow, fast
        self.rate = [0.0, 0.0, 0.0, 0.0, self.wrist_rate, self.wrist_rate, self.wrist_rate]
        self.is_wrist = [False, False, False, False, True, True, True]
        self.quarter = [False, False, False, False, False, False, True]

        # Each shape joint gets a coefficient on each of the eight's two axes, so a
        # joint can serve both -- which is what the fore-aft swing needs and the
        # lateral one does not.
        self.c_slow = [0.0] * self.N_ARM
        self.c_fast = [0.0] * self.N_ARM
        if args_cli.swing == "lateral":
            # Slow axis: the base pan, on its own. Fast axis: the elbow, with the
            # shoulder ANTI-PHASE -- at this pose opening the elbow lifts the hand and
            # lifting the shoulder drops it, so same-sign motion would cancel.
            self.c_slow[0] = 1.0
            self.c_fast[1] = -1.0
            self.c_fast[3] = 1.0
        else:
            self._forward_axes()
            if args_cli.swing == "push":
                # No second axis: the hand just travels the measured 'straight out'
                # direction and back. One sine, no harmonic, nothing to cross -- which
                # is the whole point, and why it reads as a smooth push rather than a
                # figure being drawn.
                self.c_fast = [0.0] * self.N_ARM
        # The snap rides the fast axis, which is the elbow's in both swings.
        self.harm = [0.0 if c == 0.0 else self.snap * (1.0 if i == 3 or args_cli.swing == "forward" else 0.0)
                     for i, c in enumerate(self.c_fast)]
        self.sign = torch.ones(self.N_ARM, device=device)   # signs live in the coefficients now
        self.driven = [bool(self.is_wrist[j] and self.rate[j] > 0.0) or bool(self.c_slow[j]) or bool(self.c_fast[j])
                       for j in range(self.N_ARM)]

        g = torch.Generator(device=device)
        g.manual_seed(args_cli.seed)
        g_cpu = torch.Generator()
        g_cpu.manual_seed(args_cli.seed + 1)
        self.gen = g

        def stratified(lo: float, hi: float) -> torch.Tensor:
            """Each arm gets its own band of the range, then the bands are shuffled.
            iid draws let two arms land on the same value, which is the sync to avoid."""
            edges = torch.linspace(lo, hi, num_envs + 1, device=device)
            u = torch.rand(num_envs, device=device, generator=g)
            vals = edges[:-1] + (0.2 + 0.6 * u) * (edges[1:] - edges[:-1])
            return vals[torch.randperm(num_envs, generator=g_cpu).to(device)]

        periods = stratified(args_cli.period_min, args_cli.period_max)
        self.periods = periods
        self.omega = 2.0 * math.pi / periods
        self.rate_drift = DRIFT_RATE * self.wander
        self.size_drift = DRIFT_SIZE * self.wander
        self.centre_drift = torch.tensor(CENTRE_DRIFT, device=device) * self.wander

        # Integrated phase, so a drifting rate never steps the hand. Every arm starts
        # at the crossing in the middle of the eight and eases into a lobe; the offset
        # only picks which lobe.
        self.theta = math.pi * torch.randint(0, 2, (num_envs,), device=device, generator=g).float()
        self.wrist_phase = 2.0 * math.pi * torch.rand(num_envs, device=device, generator=g)

        # -- Drift oscillators. Frequencies drawn per arm per channel and never in a
        # simple ratio, so the sum has no period worth speaking of over a 3-min take.
        lo_hz, hi_hz = args_cli.wander_hz_min, args_cli.wander_hz_max
        shape = (num_envs, self.N_CH, N_DRIFT_SINES)
        self.drift_w = 2.0 * math.pi * (lo_hz + (hi_hz - lo_hz) * torch.rand(shape, device=device, generator=g))
        self.drift_p = 2.0 * math.pi * torch.rand(shape, device=device, generator=g)

        # -- Noise. The tremor is a narrow band of sines, NOT white noise through a
        # low-pass. A one-pole filter looks right and is wrong for this: its output
        # still carries every frequency, attenuated only as 1/f, so its DERIVATIVE is
        # dominated by content at the control rate rather than at the corner. Measured,
        # that put the wrist at 214% of its rated speed while the budget believed 90%.
        # A sum of sines inside (1 +- TREMOR_SPREAD) * noise_hz has a velocity that is
        # actually bounded by its frequency, which is what the budget can reserve for.
        self.noise_w = torch.tensor(NOISE_WEIGHT, device=device).unsqueeze(0)
        self.sigma_tremor = max(0.0, args_cli.noise)
        self.sigma_jitter = max(0.0, args_cli.jitter)
        tshape = (num_envs, self.N_ARM, N_TREMOR_SINES)
        f_hz = max(0.0, args_cli.noise_hz) * (1.0 + TREMOR_SPREAD * (2.0 * torch.rand(tshape, device=device, generator=g) - 1.0))
        self.tremor_w = 2.0 * math.pi * f_hz
        self.tremor_p = 2.0 * math.pi * torch.rand(tshape, device=device, generator=g)
        # Each sine has std 1/sqrt(2); K independent ones sum to std sqrt(K/2).
        self.tremor_gain = 1.0 / math.sqrt(N_TREMOR_SINES / 2.0)

        # Hoisted out of compute(): this runs every control step for the whole take.
        self._rate = torch.tensor(self.rate, device=device).unsqueeze(0)
        self._harm = torch.tensor(self.harm, device=device).unsqueeze(0)
        self._quarter = torch.tensor(self.quarter, device=device).unsqueeze(0)
        self._is_wrist = torch.tensor(self.is_wrist, device=device).unsqueeze(0)
        self._c_slow = torch.tensor(self.c_slow, device=device).unsqueeze(0)
        self._c_fast = torch.tensor(self.c_fast, device=device).unsqueeze(0)

        self._size_amplitudes()
        self._schedule_onsets()

        # Reset pose is latched on the first step.
        self.q_rest = torch.zeros(num_envs, self.N_ARM, device=device)
        self.rest_latched = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def _forward_axes(self):
        """Joint-space directions for 'straight out' and 'straight up', measured.

        In the sagittal plane only the shoulder and the elbow move the hand usefully:
        the pan and the forearm roll push it sideways, and the wrist barely moves it.
        So the two axes are two directions in the (J2, J4) plane, and which directions
        depends on the anchor pose -- there is no fixed pair of numbers to hard-code.
        Differentiating the FK at the pose and inverting the 2x2 gives them exactly:
        one direction that moves the hand out with no rise, one that lifts it with no
        reach. Without that inversion the two axes are not perpendicular in space and
        the figure comes out as a skewed loop rather than an eight.
        """
        base = self.base.unsqueeze(0).double()
        p0 = fk_tcp(base)[0]
        cols = []
        for j in (1, 3):
            q = base.clone()
            q[0, j] += 1e-4
            cols.append((fk_tcp(q)[0] - p0) / 1e-4)
        # Rows are (x forward, z up); columns are (J2, J4).
        A = torch.stack([torch.stack([cols[0][0], cols[1][0]]),
                         torch.stack([cols[0][2], cols[1][2]])])
        if float(torch.linalg.det(A).abs()) < 1e-6:
            raise SystemExit("[ERROR] Shoulder and elbow are singular at this anchor pose; "
                             "--swing forward has no plane to draw in. Change --elbow or --shoulder.")
        inv = torch.linalg.inv(A)
        # The push may travel tilted; the eight's fore-aft axis must stay level or the
        # figure comes out leaning.
        tilt = math.radians(args_cli.reach_tilt) if args_cli.swing == "push" else 0.0
        self.tilt_deg = math.degrees(tilt)
        d_out = inv @ torch.tensor([math.cos(tilt), math.sin(tilt)], dtype=torch.float64, device=self.dev)
        d_up = inv @ torch.tensor([0.0, 1.0], dtype=torch.float64, device=self.dev)
        d_out = d_out / d_out.abs().max()
        d_up = d_up / d_up.abs().max()
        # Metres of hand travel per unit of each direction -- how efficient it is.
        self.m_out = float(torch.linalg.vector_norm(A @ d_out))
        self.m_up = float((A @ d_up)[1])
        # The fast axis is scaled so the drawn figure has the asked-for proportions.
        r = self.m_out / (max(1e-3, args_cli.aspect) * self.m_up)
        self.axis_ratio = r
        for c, j in enumerate((1, 3)):
            self.c_slow[j] = float(d_out[c])
            self.c_fast[j] = float(d_up[c]) * r

    # -- Sizing ------------------------------------------------------------

    def _unit_wave(self, theta: torch.Tensor, j: int):
        """This joint's waveform over the loop, normalised to a peak of 1, and the
        divisor that normalised it. compute() must divide by the same number, or the
        commanded swing is not the swing the speed budget was drawn for."""
        if self.is_wrist[j]:
            trig = torch.cos if self.quarter[j] else torch.sin
            f = trig(self.rate[j] * theta)
        elif self.c_slow[j] or self.c_fast[j]:
            f = self.c_slow[j] * torch.sin(self.slow * theta)
            if self.c_fast[j]:
                g = torch.sin(self.fast * theta)
                if self.harm[j]:
                    # A harmonic does not simply add its amplitude to the peak -- the
                    # two terms peak at different angles -- so the divisor below is
                    # measured, not 1+|h|.
                    g = g + self.harm[j] * torch.sin(2.0 * self.fast * theta)
                f = f + self.c_fast[j] * g
        else:
            return torch.zeros_like(theta), 1.0
        norm = float(f.abs().max().clamp_min(1e-6))
        return f / norm, norm

    def _noise_speed(self) -> torch.Tensor:
        """Peak joint speed the two noise layers command, per joint. (7,)

        Tremor is band-limited by construction, so its peak rate is 2*pi*f_max times
        its peak amplitude. Jitter is uncorrelated frame to frame, so a full swing of
        it is spent within one control period -- which is why a tiny jitter is
        expensive: 2 mrad at 50 Hz already costs 0.5 rad/s.
        """
        w = torch.tensor(NOISE_WEIGHT, device=self.dev)
        f_max = args_cli.noise_hz * (1.0 + TREMOR_SPREAD)
        v_tremor = 2.0 * math.pi * f_max * NOISE_PEAK * self.sigma_tremor * w
        # Two consecutive jitter samples are independent, so a single control step can
        # swing the full clamp-to-clamp range -- hence the factor of two.
        v_jitter = 2.0 * NOISE_PEAK * self.sigma_jitter * w / self.dt
        return v_tremor + v_jitter

    def _size_amplitudes(self):
        """Amplitude per joint per arm: as far as it can swing inside its speed budget
        after the noise takes its share, then inside its position limits, then inside
        the table clearance."""
        theta = torch.linspace(0.0, 2.0 * math.pi, self.SAMPLES, device=self.dev)
        dtheta = float(theta[1] - theta[0])
        waves, slopes, norms = [], [], []
        for j in range(self.N_ARM):
            w, norm = self._unit_wave(theta, j)
            waves.append(w)
            norms.append(norm)
            # Peak |dw/dtheta| of the unit waveform. Peak joint speed for amplitude A
            # is A * omega * this, so the budget inverts directly. Doing it numerically
            # rather than analytically keeps it correct for any waveform, harmonics
            # and all.
            d = (torch.roll(w, -1) - torch.roll(w, 1)) / (2.0 * dtheta)
            slopes.append(float(d.abs().max()))
        self.waves = torch.stack(waves, dim=1)          # (S, 7)
        self.slopes = slopes
        self.wave_norm = torch.tensor(norms, device=self.dev).unsqueeze(0)

        # The wrist cone at PHI evenly spaced offsets against the eight.
        phi = torch.linspace(0.0, 2.0 * math.pi, self.PHI + 1, device=self.dev)[:-1]
        wg = torch.zeros(self.PHI, 3, device=self.dev)
        for c, j in enumerate(range(4, 7)):
            trig = torch.cos if self.quarter[j] else torch.sin
            wg[:, c] = trig(phi) / norms[j] if norms[j] else 0.0
        # The reachable-set grid, built once: every phase of the eight crossed with
        # every phase of the wrist cone.
        grid = self.waves.repeat_interleave(self.PHI, dim=0)
        grid[:, 4:7] = wg.repeat(self.SAMPLES, 1)
        self._grid = grid

        vscale = max(1e-3, args_cli.vel_limit_scale)
        effort = [args_cli.pan_effort, args_cli.shoulder_effort, 0.0, args_cli.elbow_effort,
                  args_cli.twist_effort, args_cli.wrist_effort, args_cli.wrist_effort]
        if args_cli.swing == "forward":
            # The shoulder is no longer an assist here -- it carries half of both axes,
            # so it gets the elbow's allowance rather than the assist's.
            effort[1] = args_cli.elbow_effort
        elif args_cli.swing == "push":
            effort[1] = args_cli.elbow_effort
        v_noise = self._noise_speed()
        # The budget is drawn against the fastest the wander can push the rate, so the
        # arm stays legal at the top of the drift rather than only on average.
        omega_max = self.omega * (1.0 + self.rate_drift)

        amp = torch.zeros(self.N, self.N_ARM, device=self.dev)
        self.v_budget = torch.zeros(self.N_ARM, device=self.dev)
        self.pos_capped = [False] * self.N_ARM
        for j in range(self.N_ARM):
            if not self.driven[j] or slopes[j] <= 1e-6:
                continue
            ceiling = effort[j] * V_LIM[j] * vscale
            # Arithmetic, not quadrature. Combining the two peaks as sqrt(a^2 + b^2)
            # is the right STATISTICAL answer and the wrong one here: over a 9000-step
            # take the peaks do line up, and measured, that let the wrist reach 120% of
            # its rated speed against a budget that believed 95%. Subtracting outright
            # is a true bound, and the cost shows up honestly as a smaller eight.
            v_wave = max(0.0, ceiling - float(v_noise[j]))
            self.v_budget[j] = v_wave
            want = v_wave / (omega_max * slopes[j])
            headroom = max(0.0, min(float(self.base[j]) - Q_LO[j], Q_HI[j] - float(self.base[j]))
                           - float(self.centre_drift[j]))
            # Recorded here, at the clamp itself. Inferring it later by comparing the
            # final amplitude against the budgeted one cannot tell a position limit
            # apart from the deliberate cuts that follow -- the geometry rescale, the
            # table preflight, --amplitude -- and reports all of them as limits hit.
            self.pos_capped[j] = bool((want > headroom + 1e-4).any())
            amp[:, j] = want.clamp(max=headroom)
        # -- Keep the plane figure a plane figure ---------------------------
        # When two joints share an axis, the budget sizes them independently and the
        # ratio between them drifts off the measured direction -- and that ratio IS
        # the geometry: get it wrong and the hand traces a skewed loop instead of an
        # eight standing in the sagittal plane. So the shape joints are scaled as one,
        # by whichever of them runs out of speed first.
        pair = [j for j in (0, 1, 3) if self.driven[j]]
        if len(pair) > 1 and args_cli.swing in ("forward", "push"):
            share = torch.stack([amp[:, j] / max(1e-6, norms[j]) for j in pair], dim=1).min(dim=1).values
            for j in pair:
                amp[:, j] = share * norms[j]

        self.amp_speed = amp.clone()
        self.v_noise = v_noise

        # -- FK preflight ---------------------------------------------------
        # Worst case, not nominal: full-size figure, centre drifted as far as it goes,
        # noise at its clamp. Only the shape joints are shrunk -- the wrist cone barely
        # moves the hand, so shrinking it would cost the twirl for nothing.
        #
        # The centre drifts are FOUR INDEPENDENT channels, so folding them into the
        # per-joint amplitude the way the noise is folded does not bound them: the grid
        # only ever visits combinations that lie on the waveform, and never the one
        # where the shoulder drifts up while the elbow drifts down. Measured, that let
        # a low anchor pose reach 0.15 m against a 0.20 m floor. Instead each centre is
        # pushed the way that LOWERS the hand -- read off the sign of dz/dq -- and the
        # sweep runs around that displaced pose.
        dz = torch.zeros(self.N_ARM, device=self.dev)
        b64 = self.base.unsqueeze(0).double()
        z0 = fk_tcp(b64)[0, 2]
        for j in range(self.N_ARM):
            qd = b64.clone()
            qd[0, j] += 1e-4
            dz[j] = ((fk_tcp(qd)[0, 2] - z0) / 1e-4).float()
        self.base_worst = self.base - torch.sign(dz) * self.centre_drift
        margin = NOISE_PEAK * (self.sigma_tremor + self.sigma_jitter) * self.noise_w[0]
        shape_cols = torch.tensor([0, 1, 3], device=self.dev)
        self.shrink = torch.ones(self.N, device=self.dev)
        self.min_z = torch.zeros(self.N, device=self.dev)
        # Batched over the fleet: at 64 envs a per-arm Python loop over the grid is
        # minutes of startup for nothing.
        for _ in range(60):
            q = self._reachable_q(amp + margin, worst=True)            # (N, S*K, 7)
            z = fk_tcp(q.reshape(-1, self.N_ARM))[:, 2].reshape(self.N, -1)
            self.min_z = z.min(dim=1).values
            bad = self.min_z < args_cli.min_height
            if not bool(bad.any()):
                break
            amp[bad.unsqueeze(-1) & (torch.zeros_like(amp, dtype=torch.bool).index_fill_(1, shape_cols, True))] *= 0.95
            self.shrink[bad] *= 0.95
        # Asked-for restraint, applied last: the budget and the preflight have already
        # set what the arm MAY do, and this is how much of that to actually use.
        if args_cli.amplitude != 1.0:
            amp = amp * max(0.0, args_cli.amplitude)
        self.amp = amp

        # Peak speed actually commanded, per arm per joint, after every cap.
        slope_t = torch.tensor(slopes, device=self.dev).unsqueeze(0)
        self.vpeak = amp * omega_max.unsqueeze(-1) * slope_t

        # Reach of the nominal path, for the log.
        p = fk_tcp(self._reachable_q(amp[0]))
        self.extent = (float(p[:, 1].max() - p[:, 1].min()),
                       float(p[:, 2].max() - p[:, 2].min()),
                       float(p[:, 0].max() - p[:, 0].min()))

    def _reachable_q(self, amp_e: torch.Tensor, worst: bool = False) -> torch.Tensor:
        """Every pose these arms can reach at full size. amp_e (N,7) -> (N, S*PHI, 7),
        or amp_e (7,) -> (S*PHI, 7).

        Not one loop: the wrist cone runs on its own phase, and at a fractional
        --wrist_rate it never repeats against the eight, so over a 3-minute take the
        two drift through every relative phase. Checking a single loop would miss the
        combinations that hang the hand lowest, so the grid sweeps the offset too.
        """
        w = self._grid                                                 # (S*K, 7)
        batched = amp_e.dim() == 2
        a = (self.sign * amp_e).unsqueeze(-2) if batched else (self.sign * amp_e).unsqueeze(0)
        origin = self.base_worst if worst else self.base
        q = origin + w * a                                             # (N, S*K, 7) or (S*K, 7)
        q[..., 2] = origin[2] - self.counter_roll * (q[..., 0] - origin[0])
        return torch.clamp(q, self.q_lo.squeeze(0), self.q_hi.squeeze(0))

    def _schedule_onsets(self):
        """Everyone in within --start_spread seconds. A stagger long enough to notice
        reads as half the fleet being broken, which is not what this take is for; at
        the default of 0 the whole fleet poses and starts drawing together."""
        spread = max(0.0, args_cli.start_spread)
        step = spread / max(1, self.N - 1) if self.N > 1 else 0.0
        slots = torch.arange(self.N, device=self.dev, dtype=torch.float32) * step
        g_cpu = torch.Generator()
        g_cpu.manual_seed(args_cli.seed + 2)
        perm_p = torch.randperm(self.N, generator=g_cpu).to(self.dev)
        perm_d = torch.randperm(self.N, generator=g_cpu).to(self.dev)
        self.t_pose = torch.empty(self.N, device=self.dev)
        self.t_pose[perm_p] = args_cli.pose_first + slots
        self.t_draw = torch.empty(self.N, device=self.dev)
        self.t_draw[perm_d] = args_cli.draw_first + slots
        # The two ramps overlap: an arm starts growing its eight while it is still
        # rising out of the reset pose, so the take opens on a fleet already in motion
        # rather than on a second of arms standing up first.
        self.t_draw = torch.maximum(self.t_draw, self.t_pose + 0.3 * self.pose_ramp)

    # -- Reporting ---------------------------------------------------------

    def _span(self, t: torch.Tensor, nd: int = 2, deg: bool = False) -> str:
        """Per-arm values, or their range once the fleet is too big to list. A 64-wide
        list of joint angles is not a log line anyone reads."""
        v = [math.degrees(x) for x in t.tolist()] if deg else t.tolist()
        if len(v) <= 8:
            return str([round(x, nd) if not deg else round(x) for x in v])
        lo, hi = min(v), max(v)
        return f"[{round(lo, nd) if not deg else round(lo)}..{round(hi, nd) if not deg else round(hi)}]"

    def report(self) -> list[str]:
        deg = lambda t: self._span(t, deg=True)
        pct = [f"J{j+1} {100.0 * float(self.vpeak[:, j].max()) / V_LIM[j]:.0f}%"
               for j in range(self.N_ARM) if self.driven[j]]
        if self.counter_roll and self.driven[0]:
            # J3 has no waveform of its own; it mirrors the pan, so it costs exactly
            # that share of J1's speed -- and nothing at all when the pan is idle.
            j3 = self.counter_roll * float(self.vpeak[:, 0].max()) / V_LIM[2]
            pct.insert(1, f"J3 {100.0 * j3:.0f}%")
        noise_pct = " ".join(f"J{j+1} {100.0 * float(self.v_noise[j]) / V_LIM[j]:.0f}%"
                             for j in (0, 3, 5) )
        lines = [
            f"Motion: {args_cli.swing} swing, "
            + ("a single fore-aft sine, no figure" if args_cli.swing == "push"
               else ('upright 8' if args_cli.upright else 'lying infinity sign'))
            + (f" | fore-aft axis J2 {self.c_slow[1]:+.2f} J4 {self.c_slow[3]:+.2f} ({self.m_out:.2f} m/rad)"
               + (f", vertical axis J2 {self.c_fast[1]:+.2f} J4 {self.c_fast[3]:+.2f} ({self.m_up:.2f} m/rad), "
                  f"aspect {args_cli.aspect:.1f}" if args_cli.swing == "forward"
                  else f", tilted {self.tilt_deg:.0f} deg above horizontal")
               if args_cli.swing in ("forward", "push") else "") + " | "
            f"nominal path {self.extent[0]:.2f} m wide x {self.extent[1]:.2f} m tall x {self.extent[2]:.2f} m deep "
            f"(arm 0, before the centre drift moves it around)",
            f"Amplitude scale {args_cli.amplitude:.2f} of what the budget and the table allow",
            f"Amplitudes (deg): pan J1 {deg(self.amp[:, 0])} | shoulder J2 {deg(self.amp[:, 1])} | "
            f"ELBOW J4 {deg(self.amp[:, 3])} | twist J5 {deg(self.amp[:, 4])} | "
            f"wrist J6 {deg(self.amp[:, 5])} J7 {deg(self.amp[:, 6])}",
            f"Peak wave speed vs rated Panda: {' '.join(pct)}"
            + (f" (ceiling raised x{args_cli.vel_limit_scale:.2f})" if args_cli.vel_limit_scale != 1.0 else ""),
            f"Noise reserved out of that budget: {noise_pct} (tremor {self.sigma_tremor * 1000:.0f} mrad "
            f"@ {args_cli.noise_hz:.1f} Hz + jitter {self.sigma_jitter * 1000:.1f} mrad/step, at the wrist)",
            f"Wander {self.wander:.2f}: rate +-{100 * self.rate_drift:.0f}%, size -{100 * self.size_drift:.0f}%, "
            f"centres J2 {self.centre_drift[1]:.2f} J4 {self.centre_drift[3]:.2f} J6 {self.centre_drift[5]:.2f} "
            f"J7 {self.centre_drift[6]:.2f} rad, drifting at {args_cli.wander_hz_min:.3f}-{args_cli.wander_hz_max:.3f} Hz",
            f"Nominal periods {self._span(self.periods)} s | elbow "
            f"{self._span((self.fast if any(self.c_fast) else self.slow) / self.periods)} cycles/s "
            f"(two reversals each) | "
            f"wrist {self._span(self.wrist_rate / self.periods)} cycles/s",
            f"Worst-case hand clearance: {self._span(self.min_z)} m (floor {args_cli.min_height:.2f})",
            f"Every arm at full size by t={float(self.t_draw.max()) + self.draw_ramp:.1f}s "
            f"(pose {self._span(self.t_pose, 1)}, draw {self._span(self.t_draw, 1)})",
        ]
        if float(self.shrink.min()) < 0.999:
            lines.append(f"[WARN] Table clearance shrank the eight to {self._span(self.shrink)} "
                         f"of the speed budget. Raise --elbow (less negative), cut --wander/--noise, or lower "
                         f"--min_height to swing wider.")
        hit = [f"J{j+1}" for j in range(self.N_ARM) if self.pos_capped[j]]
        if hit:
            lines.append(f"[WARN] Position limits capped {', '.join(hit)} below its speed budget. "
                         f"Move the anchor pose off the stop, or accept the smaller swing.")
        if float(self.v_noise.max()) > 0.0:
            worst = max(range(self.N_ARM), key=lambda j: float(self.v_noise[j]) / V_LIM[j])
            frac = float(self.v_noise[worst]) / V_LIM[worst]
            if frac > 0.5:
                lines.append(f"[WARN] Noise alone eats {100 * frac:.0f}% of J{worst+1}'s rated speed, leaving little "
                             f"for the eight. Lower --noise_hz (cheapest), --noise, or --jitter.")
        return lines

    # -- Runtime -----------------------------------------------------------

    def reset_idx(self, ids):
        self.rest_latched[ids] = False

    def _drift(self, t: float) -> torch.Tensor:
        """Slow random-ish drift per arm per channel, in about [-1, 1]. (N, N_CH).

        A sum of sines rather than a random walk: it is stateless, exactly repeatable
        from --seed, and cannot wander off and stay off the way an integrated walk can.
        The gain opens it out toward the +-1 clamp the caller applies; every bound in
        the preflight is that clamp, so clipping is safe, it only flattens a peak.
        """
        if self.wander <= 0.0:
            return torch.zeros(self.N, self.N_CH, device=self.dev)
        return torch.sin(self.drift_w * t + self.drift_p).mean(dim=-1) * DRIFT_GAIN

    def compute(self, q_now: torch.Tensor):
        """q_now: (N, 7) current arm joint positions. Returns (N, 8) action."""
        self.global_time += self.dt
        t = self.global_time

        fresh = ~self.rest_latched
        if fresh.any():
            self.q_rest[fresh] = q_now[fresh]
            self.rest_latched[fresh] = True

        beta = smoothstep((t - self.t_pose) / self.pose_ramp)    # reset -> anchor pose
        gamma = smoothstep((t - self.t_draw) / self.draw_ramp)   # still -> full eight

        d = self._drift(t).clamp(-1.0, 1.0)

        # -- Advance the phase. Integrated, not omega*t: the rate drifts, and computing
        # the phase from a changing rate would teleport the hand.
        omega_eff = self.omega * (1.0 + self.rate_drift * d[:, 0])
        self.theta = self.theta + omega_eff * self.dt

        # Size only ever shrinks from the budgeted amplitude, never grows past it.
        size = (1.0 - self.size_drift * 0.5 * (1.0 + d[:, 1])).unsqueeze(-1) * gamma.unsqueeze(-1)

        theta = self.theta.unsqueeze(-1).repeat(1, self.N_ARM)
        theta[:, 4:7] = theta[:, 4:7] + self.wrist_phase.unsqueeze(-1)

        a = self._rate * theta
        f_wrist = torch.where(self._quarter, torch.cos(a), torch.sin(a))
        g = torch.sin(self.fast * theta) + self._harm * torch.sin(2.0 * self.fast * theta)
        f_shape = self._c_slow * torch.sin(self.slow * theta) + self._c_fast * g
        f = torch.where(self._is_wrist, f_wrist, f_shape)
        # The same divisor the budget was measured against, so the commanded peak speed
        # is the peak speed that was budgeted for.
        f = f / self.wave_norm

        # -- The centre of the eight slides slowly around.
        centre = torch.zeros(self.N, self.N_ARM, device=self.dev)
        for c, j in enumerate((1, 3, 5, 6)):
            centre[:, j] = self.centre_drift[j] * d[:, 2 + c]

        q_des = self.base.unsqueeze(0) + centre + self.sign.unsqueeze(0) * self.amp * f * size

        # -- Noise, layered on the finished command in the usual way: a band of sines
        # for the tremor, raw white noise for the jitter.
        if self.sigma_tremor > 0.0:
            shake = torch.sin(self.tremor_w * t + self.tremor_p).sum(dim=-1) * self.tremor_gain
            shake = shake.clamp(-NOISE_PEAK, NOISE_PEAK) * self.sigma_tremor
            q_des = q_des + shake * self.noise_w * beta.unsqueeze(-1)
        if self.sigma_jitter > 0.0:
            w = torch.randn(self.N, self.N_ARM, device=self.dev, generator=self.gen)
            q_des = q_des + w.clamp(-NOISE_PEAK, NOISE_PEAK) * self.sigma_jitter * self.noise_w * beta.unsqueeze(-1)

        # J3 mirrors whatever the pan ended up doing, noise included, so the hand keeps
        # facing forward through the shake as well as through the sway.
        q_des[:, 2] = self.base[2] - self.counter_roll * (q_des[:, 0] - self.base[0])
        q_des = torch.clamp(q_des, self.q_lo, self.q_hi)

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
            out.append(f"WINDUP {int(gm * 100)}%")
        else:
            out.append("EIGHT")
    return out


def raise_velocity_ceiling(robot_cfg, scale: float):
    """Let the actuators actually deliver the commanded speed. Isaac clamps joint
    velocity at the actuator's limit, so a budget drawn above the rated speed would
    otherwise just saturate and drag the motion out of phase."""
    if scale <= 1.0:
        return []
    raised = []
    for name, act in robot_cfg.actuators.items():
        lim = getattr(act, "velocity_limit", None)
        if lim is None:
            continue
        try:
            if isinstance(lim, dict):
                act.velocity_limit = {k: v * scale for k, v in lim.items()}
            else:
                act.velocity_limit = lim * scale
            raised.append(name)
        except Exception:
            pass
    return raised


# -- Main --------------------------------------------------------------------

def main():
    if args_cli.seed is not None:
        torch.manual_seed(args_cli.seed)

    # The joint-position variant, not IK-Rel: the joints are commanded directly.
    task = "Isaac-Stack-Cube-Franka-v0"
    env_cfg = parse_env_cfg(task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric)

    if args_cli.decimation > 0:
        env_cfg.decimation = args_cli.decimation
        env_cfg.sim.render_interval = args_cli.decimation

    env_cfg.episode_length_s = max(300.0, args_cli.video_seconds + 30.0)

    # Stiff PD. With the default gains the arm sags behind the command, which at this
    # speed flattens the eight and drags the wrist cone out of phase; at the high-PD
    # gains the commanded angles are close to the angles you see.
    env_cfg.scene.robot = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    env_cfg.scene.robot.spawn.semantic_tags = [("class", "robot")]
    raised = raise_velocity_ceiling(env_cfg.scene.robot, args_cli.vel_limit_scale)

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

    # No cuts: nothing may terminate the episode mid-take.
    if hasattr(env_cfg, "terminations"):
        if hasattr(env_cfg.terminations, "success"):
            env_cfg.terminations.success = None
        for term_name in ["cube_1_dropping", "cube_2_dropping", "cube_3_dropping"]:
            if hasattr(env_cfg.terminations, term_name):
                setattr(env_cfg.terminations, term_name, None)

    control_dt = env_cfg.sim.dt * env_cfg.decimation

    print("======================================================================", flush=True)
    print(f"[INFO] Stage FIGURE-8 (elbow-driven, wandering, wrist twirl) | Task: {task} | num_envs: {args_cli.num_envs}", flush=True)
    print(f"[INFO] Take: {args_cli.video_seconds:.1f}s ({args_cli.video_length} steps) | "
          f"{args_cli.video_width}x{args_cli.video_height} | capture {video_capture_fps} fps -> {args_cli.video_fps} fps", flush=True)
    print(f"[INFO] Control: {1.0 / control_dt:.0f} Hz (decimation {env_cfg.decimation}) | finger gap {gap * 1000:.0f} mm", flush=True)
    if raised:
        print(f"[INFO] Actuator velocity ceiling raised x{args_cli.vel_limit_scale:.2f} on: {', '.join(raised)}", flush=True)
    print("======================================================================", flush=True)

    recorder = None
    if args_cli.video:
        env = gym.make(task, cfg=env_cfg, render_mode="rgb_array")
        recorder = StreamingVideoWriter(args_cli.video_folder, video_capture_fps, args_cli.video_fps)
        print(f"[INFO] Recording continuous 2K video to: {os.path.abspath(args_cli.video_folder)}", flush=True)
    else:
        env = gym.make(task, cfg=env_cfg)

    obs, info = env.reset()
    sm = Figure8SM(dt=control_dt, num_envs=env.unwrapped.num_envs, device=env.unwrapped.device)

    hand_z = float(fk_tcp(sm.base.unsqueeze(0))[0, 2])
    print(f"[INFO] Anchor pose: elbow J4 {args_cli.elbow:+.2f} rad ({human_elbow_deg(args_cli.elbow):.0f} deg human) | "
          f"shoulder J2 {args_cli.shoulder:+.2f} | wrist J6 {args_cli.wrist:+.2f} | "
          f"fingertips {hand_z:.2f} m above the table | speed x{args_cli.speed:.2f}", flush=True)
    for line in sm.report():
        print(f"[INFO] {line}", flush=True)

    if args_cli.video:
        params_path = os.path.join(args_cli.video_folder, "params.txt")
        write_params_file(sm, hand_z, task, env.unwrapped.num_envs, video_capture_fps,
                          control_dt, env_cfg.decimation, params_path)
        print(f"[INFO] Parameters written to: {os.path.abspath(params_path)}", flush=True)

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
                if step == 1 or step % 200 == 0:
                    # Tracking error on the two joints doing the work. If these grow, the
                    # PD is losing the race and the amplitudes or the period want easing.
                    err = (actions[:, :7] - robot.data.joint_pos[:, :7]).abs()
                    print(f"[{step:5d}] t={sm.global_time:6.1f}s | fleet: {phase_labels(beta, gamma)} | "
                          f"lag J4 {err[:, 3].max():.3f} J6 {err[:, 5].max():.3f} rad", flush=True)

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
