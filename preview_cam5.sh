#!/usr/bin/env bash
# Short cam5 clips across background options, one frame grabbed from each.
set +u
source /home/truongnq/miniconda3/etc/profile.d/conda.sh
conda activate env_isaaclab
cd /home/truongnq/Desktop/3cube
export OMNI_KIT_ACCEPT_EULA=YES
FF=$(python -c "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())")
OUT=videos/cam5_options; mkdir -p $OUT

CAM=(--cam_origin world --cam_eye 3.165 2.122 0.580 --cam_lookat 1.656 0.883 0.148)
COMMON=(--headless --num_envs 64 --video_seconds 10 --video_fps 60
        --video_width 2048 --video_height 1080
        --hunt_height 0.110 0.165 --hunt_rate 3.4 --speed 1.3 --hunt_radius 0.052 0.052
        --breathe 0.0 --explore_drift 0.0 --act_noise 0.022 --rot_noise 0.060 --seed 7)

shot() {  # $1 = name, rest = background args
  local name=$1; shift
  echo "=== [$name] start $(date +%H:%M:%S) : $* ==="
  rm -rf "$OUT/$name"
  python stage_hover.py "${COMMON[@]}" "${CAM[@]}" --video_folder "$OUT/$name" "$@"
  $FF -y -v error -ss 8 -i "$OUT/$name/rl-video-step-0.mp4" -frames:v 1 "$OUT/${name}.png"
  echo "=== [$name] done $(date +%H:%M:%S) ==="
}

shot navy_dim   --bg_color blue   --bg_intensity 1000 --key_light 3000
shot navy_deep  --bg_color blue   --bg_intensity 500  --key_light 3500
shot black      --bg_color black
shot teal       --bg_color teal   --bg_intensity 1200 --key_light 3000
shot purple     --bg_color purple --bg_intensity 1200 --key_light 3000
echo "=== ALL PREVIEWS DONE $(date +%H:%M:%S) ==="
ls -lh $OUT/*.png
