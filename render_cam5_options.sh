#!/usr/bin/env bash
# Full 3-minute cam5 takes, one per background option.
# Ordered best-first, so killing the tail still leaves the good ones done.
set +u
source /home/truongnq/miniconda3/etc/profile.d/conda.sh
conda activate env_isaaclab
cd /home/truongnq/Desktop/3cube
export OMNI_KIT_ACCEPT_EULA=YES
FF=$(python -c "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())")

CAM=(--cam_origin world --cam_eye 3.165 2.122 0.580 --cam_lookat 1.656 0.883 0.148)
COMMON=(--headless --num_envs 64 --video_seconds 180 --video_fps 60
        --video_width 2048 --video_height 1080
        --hunt_height 0.110 0.165 --hunt_rate 3.4 --speed 1.3 --hunt_radius 0.052 0.052
        --breathe 0.0 --explore_drift 0.0 --act_noise 0.022 --rot_noise 0.060 --seed 7)

take() {  # $1 = name, rest = background args
  local name=$1; shift
  local dir="videos/stage_hover_cam5_${name}"
  echo "=== [$name] start $(date +%H:%M:%S) : $* ==="
  rm -rf "$dir"
  python stage_hover.py "${COMMON[@]}" "${CAM[@]}" --video_folder "$dir" "$@"
  echo "=== [$name] exit=$? at $(date +%H:%M:%S) ==="
  $FF -y -v error -ss 90 -i "$dir/rl-video-step-0.mp4" -frames:v 1 "videos/cam5_final_${name}.png" 2>/dev/null
}

take navy_deep --bg_color blue   --bg_intensity 500  --key_light 3500
take black     --bg_color black
take navy_dim  --bg_color blue   --bg_intensity 1000 --key_light 3000
take teal      --bg_color teal   --bg_intensity 1200 --key_light 3000
take purple    --bg_color purple --bg_intensity 1200 --key_light 3000

echo "=== ALL DONE $(date +%H:%M:%S) ==="
ls -lh videos/stage_hover_cam5_*/*.mp4
