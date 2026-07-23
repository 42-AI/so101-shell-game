# LeRobot SO100 

## Requirements

### Venv

You need to create a virtual environment with conda.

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

When you have the ports of the follower and the leader arms, you need to add access to them with the path given is the previous command.

```bash
sudo chmod 666 [port]
```

## Run calibration

And then you can run the calibration:

```bash
lerobot-calibrate     
    --robot.type=so100_follower     
    --robot.port=[follower_port]    
    --robot.id=magnus_follower
```

And for the leader:

```bash
lerobot-calibrate     
    --robot.type=so100_leader     
    --robot.port=[leader_port]    
    --robot.id=magnus_leader
```

# Teleoperate

You can then run the teleoperation:

```bash
lerobot-teleoperate
    --robot.type=so100_follower
    --robot.port=[follower_port]
    --robot.id=magnus_follower
    --teleop.type=so100_leader
    --teleop.port=[leader_port]
    --teleop.id=magnus_leader
```