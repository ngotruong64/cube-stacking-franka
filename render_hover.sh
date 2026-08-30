#!/usr/bin/env bash
# Render stage_hover from two saved camera angles, 3 minutes each, 2K @ 60 fps.
#
#   ./render_hover.sh                       # run in this terminal
#   setsid nohup ./render_hover.sh > render_hover.log 2>&1 < /dev/null &
#                                           # run detached; survives closing the terminal
#
# cam2 is a high angle where the 64-env grid fills the frame -- no sky is
# visible, so it keeps the stock white dome. cam5 sits low and does show a strip
# of sky, so it gets the navy dome plus a white key light to keep the arms from
# being tinted blue.
#
# Isaac Sim's conda activate scripts read unset vars, so `set -u` must stay off.
set +u
source /home/truongnq/miniconda3/etc/profile.d/conda.sh
conda activate env_isaaclab
cd /home/truongnq/Desktop/3cube
export OMNI_KIT_ACCEPT_EULA=YES

COMMON=(--headless --num_envs 64
        --video --video_seconds 180 --video_fps 60 --video_width 2048 --video_height 1080
        --hunt_height 0.110 0.165 --hunt_rate 3.4 --speed 1.3 --hunt_radius 0.052 0.052
        --breathe 0.0 --explore_drift 0.0 --act_noise 0.022 --rot_noise 0.060)

run() {  # $1 = output tag, rest = camera + look args
  local tag=$1; shift
  echo "=== [$tag] start $(date +%H:%M:%S) ==="
  python stage_hover.py "${COMMON[@]}" --video_folder "videos/stage_hover_${tag}" "$@"
  echo "=== [$tag] exit=$? at $(date +%H:%M:%S) ==="
}

# cam_args_2.txt -- stock white background
run cam2 --cam_origin world --cam_eye 6.334 5.955 2.707 --cam_lookat 5.098 4.671 1.799

# cam_args_5.txt -- navy sky, white key light
run cam5 --bg_color blue --key_light 2500 \
         --cam_origin world --cam_eye 3.165 2.122 0.580 --cam_lookat 1.656 0.883 0.148

echo "=== ALL DONE $(date +%H:%M:%S) ==="
ls -lh videos/stage_hover_cam2 videos/stage_hover_cam5
