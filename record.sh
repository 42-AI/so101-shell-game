#!/usr/bin/env bash
# Enregistrement LeRobot (SO-101) avec des chemins de périphériques stables.
# Usage : ./record.sh
set -euo pipefail

# --- Périphériques (chemins fixes, ne changent pas au rebranchement) ---
FOLLOWER_PORT=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B7B016645-if00
LEADER_PORT=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B41532518-if00
CAM_FRONT=/dev/v4l/by-id/usb-icSpring_icspring_camera_20240307110322-video-index0
CAM_PHONE=/dev/video6   # DroidCam, fixé via /etc/modprobe.d/droidcam.conf

# --- Dataset ---
HF_USER=${HF_USER:-rbalazs}
DATASET_NAME=LeftCup-1
DATASET_ROOT="$HOME/.cache/huggingface/lerobot/$DATASET_NAME"
TASK="Pick up the left cup and put it down"
NUM_EPISODES=20

# --- Vérification des périphériques ---
missing=0
for dev in "$FOLLOWER_PORT" "$LEADER_PORT" "$CAM_FRONT" "$CAM_PHONE"; do
  if [ ! -e "$dev" ]; then
    echo "❌ Introuvable : $dev"
    missing=1
  fi
done
if [ "$missing" -eq 1 ]; then
  echo "Vérifie les branchements (et que DroidCam est lancé), puis relance."
  exit 1
fi

# Reprend le dataset s'il existe déjà, sinon en crée un nouveau
RESUME=false
[ -f "$DATASET_ROOT/meta/info.json" ] && RESUME=true
echo "✅ Périphériques OK — dataset : $DATASET_ROOT (resume=$RESUME)"

# --- Environnement conda ---
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate lerobot

lerobot-record \
  --robot.type=so101_follower \
  --robot.port="$FOLLOWER_PORT" \
  --robot.id=magnus_follower \
  --robot.cameras="{front: {type: opencv, index_or_path: $CAM_FRONT, width: 640, height: 480, fps: 30}, iphone: {type: opencv, index_or_path: $CAM_PHONE, width: 640, height: 480, fps: 30}}" \
  --teleop.type=so101_leader \
  --teleop.port="$LEADER_PORT" \
  --teleop.id=magnus_leader \
  --display_data=true \
  --dataset.repo_id="$HF_USER/$DATASET_NAME" \
  --dataset.root="$DATASET_ROOT" \
  --dataset.num_episodes=$NUM_EPISODES \
  --dataset.single_task="$TASK" \
  --dataset.streaming_encoding=true \
  --dataset.encoder_threads=2 \
  --dataset.episode_time_s=60 \
  --dataset.reset_time_s=60 \
  --resume=$RESUME


lerobot-record \           
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=magnus_follower \
  --robot.cameras="{front: {type: opencv, index_or_path: /dev/video4, width: 640, height: 480, fps: 30}, iphone: {type: opencv, index_or_path: /dev/video6, width: 640, height: 480, fps: 30}}" \
  --teleop.type=so101_leader \
  --teleop.port=/dev/ttyACM1 \
  --teleop.id=magnus_leader \
  --display_data=true \
  --dataset.repo_id=rbalazs/LeftCup-1 \
  --dataset.root=$HOME/.cache/huggingface/lerobot/LeftCup-1 \
  --dataset.num_episodes=20 \
  --dataset.single_task="Pick up the left cup and put it down" \
  --dataset.streaming_encoding=true \
  --dataset.encoder_threads=2 \
  --dataset.episode_time_s=60 \
  --dataset.reset_time_s=60 \
  --resume=true

  python -c "
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset('rbalazs/LeftCup-1')
print('Episodes:', ds.meta.total_episodes)
ds.push_to_hub()
"