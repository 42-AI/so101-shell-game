# LeRobot SO100 

This project was made by *Zihang*, *Vanessa* and *Débora* with *42 Artifical Intelligence*.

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

## Teleoperate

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

## AI agent

You can run the chatbot agent with the command:


```bash
uv run streamlit run ui/chat_interface.py
```

If you want to use the args, you can run this command:

```bash
uv run streamlit run ui/chat_interface.py -- --cpu
```

You need to put `--` one time more to tell to streamlit that it is not an argument from streamlit but from our project!

# Do your own tests!

Now, you need to open the localhost and you can talk to the agent.
For example, you can ask him "What do you see?".