# LeRobot SO101

This project was made by *Zihang*, *Vanessa*, *Débora* and *Ralph* with *42 Artifical Intelligence*.

The goal is to make an **AI agent** that can do a given task, like moving objects with a robotic arm, and adapt the task to the environment.

## Demo

Magnus plays the shell game: it watches the cups being shuffled, guesses where the ball is, and lifts the right cup.

[![Magnus finds the ball under the middle cup](assets/demo.gif)](assets/demo.mp4)


## Project structure

```
robotical/
├── agent/            # LangGraph agent (graph.py) + graph picture
├── robot/            # pick_and_place tool, RobotOneShot.py, RobotLauncher.py
├── vision/           # camera, YOLO tracking, shell game, paths.py
├── ui/               # Streamlit app
├── assets/           # images (scene.jpg, assistant.png) + demo.gif / demo.mp4
│   └── videos/       # recorded videos for simulation + luigi.mp4
├── models/           # YOLO weights: best.pt (CPU), best.engine (GPU), best.onnx
├── scripts/          # camera / dataset helper scripts
├── notebooks/        # magnus_commands.ipynb
├── cache/calibration/
└── recordings/       # game recordings (git-ignored)
```

In `.env`, a bare file name like `SIM_SHUFFLE_VIDEO=whichCup.mp4` is looked
up in `assets/videos/`, and a model name like `best.pt` in `models/`.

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

# AI agent: the shell game

Magnus watches you shuffle three cups, then lifts them one by one to find the ball.

First, copy the configuration and fill in your `GROQ_API_KEY`:

```bash
cp .env.example .env
```

### Simulation

Recorded videos instead of the camera, the arm does not move (YOLO `best.pt` on CPU):

```bash
uv run streamlit run ui/app.py --server.headless true
```

## Train the policy

The final SmolVLA policy is fine-tuned from the step-40000 checkpoint of `smolvla_demotrim`, with image augmentation so it copes with changes in lighting and camera position:

```bash
lerobot-train \
    --policy.path=outputs/train/smolvla_demotrim/checkpoints/040000/pretrained_model \
    --policy.repo_id=rbalazs/smolvla_demotrim_aug \
    --dataset.repo_id=rbalazs/SmolVLA_DemoDatasetTrim \
    --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.iphone": "observation.images.camera2"}' \
    --output_dir=outputs/train/smolvla_demotrim_aug \
    --job_name=smolvla_demotrim_aug \
    --steps=20000 \
    --batch_size=32 \
    --save_freq=2500 \
    --policy.optimizer_lr=3e-5 \
    --policy.scheduler_warmup_steps=500 \
    --policy.scheduler_decay_steps=20000 \
    --dataset.image_transforms.enable=true \
    --dataset.image_transforms.max_num_transforms=3 \
    --dataset.image_transforms.tfs='{
        "brightness":  {"weight": 1.0, "type": "ColorJitter", "kwargs": {"brightness": [0.8, 1.2]}},
        "contrast":    {"weight": 1.0, "type": "ColorJitter", "kwargs": {"contrast": [0.8, 1.25]}},
        "saturation":  {"weight": 1.0, "type": "ColorJitter", "kwargs": {"saturation": [0.7, 1.3]}},
        "color_temp":  {"weight": 2.0, "type": "PlanckianJitter", "kwargs": {"temperature": [5500, 7500]}},
        "affine":      {"weight": 1.0, "type": "RandomAffine", "kwargs": {"degrees": [-4, 4], "translate": [0.06, 0.06], "scale": [0.92, 1.08]}},
        "perspective": {"weight": 0.5, "type": "RandomPerspective", "kwargs": {"distortion_scale": 0.12, "p": 1.0}},
        "shadow":      {"weight": 0.5, "type": "RandomShadow", "kwargs": {"opacity": [0.1, 0.35]}},
        "patches":     {"weight": 0.5, "type": "GaussianPatchBrightness", "kwargs": {"num_patches": [1, 3], "factor_range": [0.7, 1.3]}},
        "motion_blur": {"weight": 0.5, "type": "MotionBlur", "kwargs": {"kernel_size": [3, 7]}},
        "sharpness":   {"weight": 0.5, "type": "SharpnessJitter", "kwargs": {"sharpness": [0.5, 1.5]}},
        "identity":    {"weight": 1.0, "type": "Identity"}
    }' \
    --wandb.enable=true
```

### Live

Live camera and real arm (YOLO `best.engine` on an NVIDIA GPU):

```bash
SIMULATION=0 uv run streamlit run ui/app.py --server.headless true
```

`SIMULATION=1` is the default in `.env`, so the arm only moves when you explicitly write `SIMULATION=0`. The cameras are set in `.env`: `AGENT_CAMERA` for the tracking, `ROBOT_CAMERAS` for the arm's policy.

Then open the address printed by Streamlit (usually http://localhost:8501) and press **Let's go!**.
