# Magnus commands (SO101)

Hardware:
- **Follower**: `/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B7B016645-if00`
- **Leader**: `/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B41532518-if00`
- **`front` camera**: `/dev/v4l/by-id/usb-icSpring_icspring_camera_20240307110322-video-index0`
- **`iphone` camera**: `/dev/video6` (DroidCam)
- **`iphone` copies**: `/dev/video20` and `/dev/video21` (see "Duplicate the DroidCam camera")

The `by-id` paths do not change when the cables are plugged back in, unlike `/dev/ttyACM*` and `/dev/videoN`.

## Run first

```bash
export HF_USER=rbalazs
hf auth login
wandb login
```

## Duplicate the DroidCam camera (`/dev/video20` and `/dev/video21`)

So that two programs can read the DroidCam image at the same time. Redo it after every reboot. DroidCam must already be running.

1. Start the copy (asks for the sudo password the first time; keep the terminal open, `Ctrl+C` to stop):

```bash
./dup_droidcam.sh
```

2. Check (`q` closes a window):

```bash
ffplay -window_title video20 -f v4l2 /dev/video20 &
ffplay -window_title video21 -left 700 -f v4l2 /dev/video21 &
```

## Teleoperate (to test the arms)

```bash
lerobot-teleoperate \
  --robot.type=so101_follower \
  --robot.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B7B016645-if00 \
  --robot.id=magnus_follower \
  --teleop.type=so101_leader \
  --teleop.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B41532518-if00 \
  --teleop.id=magnus_leader \
  --display_data=false
```

## Record episodes

Change `repo_id`, `root`, `num_episodes` and `single_task` (`left` / `middle` / `right`).

```bash
lerobot-record \
  --robot.type=so101_follower \
  --robot.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B7B016645-if00 \
  --robot.id=magnus_follower \
  --robot.cameras="{front: {type: opencv, index_or_path: /dev/v4l/by-id/usb-icSpring_icspring_camera_20240307110322-video-index0, width: 640, height: 480, fps: 30}, iphone: {type: opencv, index_or_path: /dev/video6, width: 640, height: 480, fps: 30}}" \
  --teleop.type=so101_leader \
  --teleop.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B41532518-if00 \
  --teleop.id=magnus_leader \
  --display_data=true \
  --dataset.repo_id=${HF_USER}/MyDataset \
  --dataset.root=$HOME/.cache/huggingface/lerobot/${HF_USER}/MyDataset \
  --dataset.num_episodes=10 \
  --dataset.single_task="Pick up the left cup and put it down" \
  --dataset.streaming_encoding=true \
  --dataset.encoder_threads=2 \
  --dataset.episode_time_s=60 \
  --dataset.reset_time_s=60 \
  --resume=false \
  --dataset.push_to_hub=true
```

To add episodes to an existing dataset: `--resume=true`. In that case, `--dataset.num_episodes` is the number of episodes **added**, not the total.

## Push the dataset to the hub (if forgotten)

```bash
python -c "
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset('rbalazs/MyDataset', root='$HOME/.cache/huggingface/lerobot/rbalazs/MyDataset')
print('Episodes:', ds.meta.total_episodes)
ds.push_to_hub()
"
```

## Merge datasets

```bash
lerobot-edit-dataset \
  --new_repo_id=${HF_USER}/MyDataset_all \
  --operation.type=merge \
  --operation.repo_ids="['rbalazs/MyDataset_1', 'rbalazs/MyDataset_2']" \
  --push_to_hub=true
```

## Train SmolVLA

Everything is pushed to the hub (policy and checkpoints), so training can be resumed later.

```bash
lerobot-train \
  --dataset.repo_id=${HF_USER}/MyDataset_all \
  --policy.path=lerobot/smolvla_base \
  --policy.device=cuda \
  --policy.use_amp=true \
  --policy.scheduler_decay_steps=40000 \
  --policy.push_to_hub=true \
  --policy.repo_id=${HF_USER}/smolvla_mymodel \
  --save_checkpoint_to_hub=true \
  --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.iphone": "observation.images.camera2"}' \
  --batch_size=32 \
  --num_workers=8 \
  --steps=40000 \
  --save_freq=5000 \
  --log_freq=100 \
  --output_dir=outputs/train/smolvla_mymodel \
  --job_name=smolvla_mymodel \
  --wandb.enable=true \
  --wandb.disable_artifact=true
```

- To fine-tune an already trained model, replace `--policy.path` with that model (e.g. `rbalazs/smolvla_allcups`) and lower `--steps` (e.g. 16000).
- GPU memory: about 1.6 GB + 210 MB per batch element. With 12 GB, `--batch_size=32` fits. For an effective batch of 64, add `--accelerator.gradient_accumulation.steps=2`.

Resume an interrupted training:

```bash
lerobot-train \
  --config_path=outputs/train/smolvla_mymodel/checkpoints/last/pretrained_model/train_config.json \
  --resume=true
```

## Publish a checkpoint to the hub

To use the hub path in `lerobot-rollout`:

```bash
hf upload ${HF_USER}/smolvla_mymodel outputs/train/smolvla_mymodel/checkpoints/last/pretrained_model . \
  --commit-message "SmolVLA - last checkpoint"
```

## Inference

```bash
lerobot-rollout \
  --strategy.type=base \
  --policy.path=${HF_USER}/smolvla_mymodel \
  --robot.type=so101_follower \
  --robot.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B7B016645-if00 \
  --robot.id=magnus_follower \
  --robot.cameras="{front: {type: opencv, index_or_path: /dev/v4l/by-id/usb-icSpring_icspring_camera_20240307110322-video-index0, width: 640, height: 480, fps: 30}, iphone: {type: opencv, index_or_path: /dev/video6, width: 640, height: 480, fps: 30}}" \
  --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.iphone": "observation.images.camera2"}' \
  --task="Pick up the left cup and put it down" \
  --duration=60 \
  --display_data=true
```

## Evaluation (10 episodes per position, recorded to the hub)

```bash
for POS in left middle right; do
  lerobot-rollout \
    --strategy.type=episodic \
    --policy.path=${HF_USER}/smolvla_mymodel \
    --robot.type=so101_follower \
    --robot.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B7B016645-if00 \
    --robot.id=magnus_follower \
    --robot.cameras="{front: {type: opencv, index_or_path: /dev/v4l/by-id/usb-icSpring_icspring_camera_20240307110322-video-index0, width: 640, height: 480, fps: 30}, iphone: {type: opencv, index_or_path: /dev/video6, width: 640, height: 480, fps: 30}}" \
    --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.iphone": "observation.images.camera2"}' \
    --dataset.repo_id=${HF_USER}/rollout_smolvla_mymodel_${POS} \
    --dataset.single_task="Pick up the ${POS} cup and put it down" \
    --dataset.num_episodes=10 \
    --dataset.episode_time_s=20 \
    --dataset.reset_time_s=5 \
    --display_data=true
done
```


~/miniforge3/envs/lerobot/bin/ffplay -fflags nobuffer -flags low_delay -framedrop
-f v4l2 -input_format yuyv422 -video_size 640x480 -i /dev/video4

sudo /usr/bin/python3 -I /home/rbalazs/Bureau/robotical/v4l2lb_add.py 20 21

ffmpeg -f v4l2 -input_format yuyv422 -video_size 1280x720 -framerate 30 -i /dev/video11 \
  -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p video.mp4
