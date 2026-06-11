# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Scripted robotics demos built on **NVIDIA Isaac Lab / Isaac Sim (Omniverse)**. Each script drives one or more simulated robot arms to pick-and-stack three cubes using a hand-written state machine — there is **no learning/training here**; "looks like RL" is the aesthetic goal for recorded demo videos. The cube convention everywhere is `cube_1` = blue (bottom), `cube_2` = red (middle), `cube_3` = green (top).

## Running

There is no build step, package manifest, or test suite. Scripts are run directly inside the Isaac Lab conda environment:

```bash
conda activate env_isaaclab
cd /home/truongnq/Desktop/3cube
python stage1_normal.py --num_envs 4            # run + record video
python stage1_normal.py --num_envs 4 --no-video # run, no recording
```

- Scripts import `isaaclab`, `isaaclab_tasks`, and `gymnasium`; they only work with that environment active. You cannot run or lint them without Isaac Sim installed.
- First-ever launch needs the Omniverse EULA: prefix with `OMNI_KIT_ACCEPT_EULA=YES`.
- `run_ur10_stack.py` uses **surface (suction) grippers**, which require IsaacSim 5.0+ and force `--device cpu` (the script overrides device automatically). The Franka scripts run on GPU by default.
- Headless: pass `--headless` (an `AppLauncher` arg). All `AppLauncher.add_app_launcher_args` flags (`--device`, `--headless`, etc.) are available on every script.

## Architecture

### The state-machine pattern (read `stack_cube_sm.py` first)

`stack_cube_sm.py` is the canonical reference implementation. Every other Franka script is a copy-and-modify of its `StackSM` class — they are intentionally self-contained, not shared via imports. Key pieces:

- **State enum `S`** (`REST → ABOVE_PICK → DOWN_PICK → GRASP → LIFT → ABOVE_PLACE → DOWN_PLACE → RELEASE → RETREAT → NEXT → DONE`) with two cube-stacking **phases** (phase 0: red onto blue; phase 1: green onto red; phase 2 = done).
- **`StackSM.compute(...)`** is the heart: it takes EE pose + all cube poses and returns a `(N, 7)` action `[delta_pos(3), delta_rot(3), gripper(1)]` for the **IK-relative** action space. Control is P-control on position + axis-angle orientation error, with per-state arrival thresholds (loose for transit waypoints so paths blend, tight for terminal grasp/place), EMA action smoothing, and a slow-speed scale for delicate descents.
- **Grasp orientation** (`grasp_yaw_avoiding`, `_ee_quat_from_yaw`): exploits the cube's 4-fold symmetry to choose a gripper yaw whose jaws clear neighboring cubes. The chosen pick pose/quat is *latched* at `DOWN_PICK` so the grasp doesn't twist mid-carry.
- **Resets**: `StackSM.reset_idx(ids)` resets per-env SM state; the main loop force-resets an env via `env.unwrapped._reset_idx(ids)` ~1s after the last cube lands (`force_reset_mask`), independent of the env's own success/timeout.
- The Franka task is the registered gym env `Isaac-Stack-Cube-Franka-IK-Rel-v0`. Cube and EE poses come from `env.unwrapped.scene["cube_1"|"cube_2"|"cube_3"|"ee_frame"]`, with positions made env-local by subtracting `scene.env_origins`.

### Two generations of scripts

1. **Prototypes** (`stack_cube_sm.py`, `_roundtrip`, `_jittery_fast`, `_degrading`): explore behaviors — round-trip stack+unstack, fast/jittery motion, progressive degradation. No video recording wrapper. Behavior knobs are exposed as CLI args (e.g. `--vibration_pos`, `--jitter_max`, `--chaos_mag`).

2. **Stage / scenario scripts** (`stage1_normal.py`, `stage2_jitter.py`, `stage3_drop.py`, `stage4_chaos.py`, `stack_cube_sm_scenario.py`, `stack_cube_sm_customer_flow.py`): the current demo set. Each adds **video recording** and represents an escalating failure mode. The `stage*` scripts isolate one behavior each; `stack_cube_sm_scenario.py` and `stack_cube_sm_customer_flow.py` choreograph all four stages on a single global timeline (`scenario_stage(global_time)` switches behavior at fixed wall-clock boundaries, then loops).

### Failure injection

Degraded behaviors are produced by perturbing the SM output, not by changing the goal. Patterns to recognize:
- **Jitter/vibration**: add Gaussian noise to `delta_pos`/`delta_rot` before returning (`+= torch.randn_like(...) * sigma`).
- **Random drop**: a per-env `drop_timer` that, while a cube is carried, randomly forces `gripper = +1` (open) for a fixed duration.
- **Chaos**: replace the computed action with random actions.
- Resets are also triggered on physical failure: `cube_dropped = (cube_z < threshold)` and a per-phase timeout.

### Video recording (stage/scenario scripts)

Recording uses `gym.wrappers.RecordVideo` with `--enable_cameras` (auto-set when `--video`). The pipeline: capture at the sim's natural FPS (`natural_video_fps(env_cfg)` = `1 / (sim.dt * decimation)`) to preserve real-time speed, then `convert_latest_video_fps(...)` re-encodes the latest mp4 to `--video_fps` (default 60) via `ffmpeg` (falls back to `imageio_ffmpeg`). Output goes to `--video_folder` (defaults differ per script, e.g. `videos/stage1_normal`). The `videos/` directory is git-ignored.

## Conventions when editing

- Keep each Franka script self-contained — do **not** refactor the duplicated `StackSM` into a shared module unless explicitly asked; the duplication is deliberate so each demo can diverge freely.
- New demo behaviors should be implemented as perturbations layered on top of the clean `StackSM.compute` output, following the failure-injection patterns above.
- `delta_pos`/`delta_rot` are clamped (`dpos_clamp`, `drot_clamp`); injected noise that needs to be visible must account for or bypass these clamps.
