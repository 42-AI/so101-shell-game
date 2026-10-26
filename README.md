# LeRobot SO100 

This project was made by *Zihang*, *Vanessa*, *Débora* and *Ralph* with *42 Artifical Intelligence*.

The goal is to make an **AI agent** that can do a given task, like moving objects with a robotic arm, and adapt the task to the environment.

## Requirements

### Venv

You need to create and activate a virtual environment with conda.

```bash
conda activate lerobot
```

### Install packages

First, install packages with uv:

```bash
uv sync
```

If you need to, install uv:

```bash
pip install uv
```

# Calibration

## Find ports

To find ports, run the following command:

```bash
lerobot-find-port
```

When you have the ports of the follower and the leader arms, you need to add access to them:

```bash
sudo chmod 666 /dev/ttyACM0
sudo chmod 666 /dev/ttyACM1
```

On our setup:
- **Leader** : `/dev/ttyACM0`
- **Follower** : `/dev/ttyACM1`

## Run calibration

And then you can run the calibration:

```bash
lerobot-calibrate \
    --robot.type=so100_follower \
    --robot.port=/dev/ttyACM1 \
    --robot.id=magnus_follower
```

And for the leader:

```bash
lerobot-calibrate \
    --teleop.type=so100_leader \
    --teleop.port=/dev/ttyACM0 \
    --teleop.id=magnus_leader
```

## Teleoperate

You can then run the teleoperation:

```bash
lerobot-teleoperate \
    --robot.type=so100_follower \
    --robot.port=/dev/ttyACM1 \
    --robot.id=magnus_follower \
    --teleop.type=so100_leader \
    --teleop.port=/dev/ttyACM0 \
    --teleop.id=magnus_leader
```

## Record a dataset

If `lerobot-record` is not available, install the dataset extra in your LeRobot env:

```bash
cd ~/lerobot
pip install -e ".[feetech,dataset]"
```

Before recording, find your camera index:

```bash
lerobot-find-cameras opencv
```

On our setup there are two cameras: `/dev/video4` (Innomaker U20CAM-1080p, side view) and `/dev/video6` (DroidCam virtual camera, phone view). Both run at **640×480**.

`/dev/video6` is a v4l2loopback device, so its format is fixed by the producer (the DroidCam OBS client), not by the consumer. `cap.set(CAP_PROP_FRAME_WIDTH, ...)` returns `True` but has no effect — to change the resolution, set the canvas in the DroidCam OBS client (Settings → Video → Base/Output resolution) instead.

Log in to Hugging Face to upload the dataset:

```bash
hf auth login
```

Then record episodes by teleoperating the leader arm. Replace the task description with your own values:

```bash
lerobot-record \
    --robot.type=so100_follower \
    --robot.port=/dev/ttyACM1 \
    --robot.id=magnus_follower \
    --robot.cameras="{ side: {type: opencv, index_or_path: /dev/video4, width: 640, height: 480, fps: 30}, phone: {type: opencv, index_or_path: /dev/video6, width: 640, height: 480, fps: 30} }" \
    --teleop.type=so100_leader \
    --teleop.port=/dev/ttyACM0 \
    --teleop.id=magnus_leader \
    --dataset.repo_id=rbalazs/magnus_so100_dataset \
    --dataset.num_episodes=10 \
    --dataset.single_task="Grab the object and place it in the bowl" \
    --dataset.streaming_encoding=true \
    --display_data=true
```

During recording, use the keyboard:
- **Right Arrow (`→`)** : save the episode and start the next one
- **Left Arrow (`←`)** : delete the current episode and retry
- **Escape (`ESC`)** : stop, encode videos, and upload

## AI agent

You can run the chatbot agent with the command:

```bash
uv run streamlit run ui/chat_interface.py
```

If you want to use the args, you can run this command:

```bash
uv run streamlit run ui/chat_interface.py -- --cpu
uv run streamlit run ui/chat_interface.py -- --camera-index 4
```

You need to put `--` one time more to tell to streamlit that it is not an argument from streamlit but from our project!

# Do your own tests!

Now, you need to open the localhost and you can talk to the agent.
For example, you can ask him "What do you see?".



## POLICY

lerobot-rollout \
  --strategy.type=base \
  --robot.type=so_follower \
  --robot.port=<your_robot_port> \
  --robot.cameras="{ <camera_1>: {type: opencv, index_or_path: <index_or_path>, width: 640, height: 480, fps: 30}, <camera_2>: {type: opencv, index_or_path: <index_or_path>, width: 640, height: 480, fps: 30}}" \
  --policy.path=callmeeric5/smolvla_pick_cup \
  --task="Grab the right cup then put it in the square" \
  --duration=60


lerobot-rollout \
    --strategy.type=episodic \
    --policy.path=./smolvla_pick_cup_new \
    --robot.type=so100_follower \
    --robot.port=/dev/ttyACM1 \
    --robot.id=magnus_follower \
    --teleop.type=so100_leader \
    --teleop.port=/dev/ttyACM0 \
    --teleop.id=magnus_leader \
    --dataset.repo_id=rbalazs/rollout_eval_pick_cup_20260815_134234 \
    --dataset.num_episodes=20 \
    --dataset.episode_time_s=30 \
    --dataset.reset_time_s=20 \
    --dataset.single_task="Grab the cup then put in the square" \
    --robot.cameras="{phone: {type: opencv, index_or_path: /dev/video6, width: 640, height: 480, fps: 30}, side: {type: opencv, index_or_path: /dev/video8, width: 640, height: 480, fps: 30}}" \
    --resume=true \
    --dataset.root=./data/rollout_eval_pick_cup



lerobot-record \
    --robot.type=so100_follower \
    --robot.port=/dev/ttyACM1 \
    --robot.id=magnus_follower \
    --robot.cameras="{phone: {type: opencv, index_or_path: /dev/video6, width: 640, height: 480, fps: 30}, side: {type: opencv, index_or_path: /dev/video8, width: 640, height: 480, fps: 30}}" \
    --teleop.type=so100_leader \
    --teleop.port=/dev/ttyACM0 \
    --teleop.id=magnus_leader \
    --display_data=true \
    --dataset.repo_id=rbalazs/rollout_eval_pick_cup_20260815_134234 \
    --dataset.root=./data/rollout_eval_pick_cup \
    --dataset.num_episodes=2 \
    --dataset.single_task="Grab the cup then put in the square" \
    --dataset.streaming_encoding=true \
    --dataset.encoder_threads=2 \
    --dataset.episode_time_s=120 \
    --dataset.reset_time_s=10 \
    --resume=false