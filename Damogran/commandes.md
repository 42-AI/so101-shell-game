useful commands 

lerobot-find-port

sudo chmod 666 /dev/ttyACM0
sudo chmod 666 /dev/ttyACM1

For MacOS:
mkdir -p ~/ports
ln -sf /dev/tty.usbmodem58760429511 ~/ports/leader
ln -sf /dev/tty.usbmodem5B140337691 ~/ports/follower

lerobot-calibrate \
    --robot.type=so101_follower \
    --robot.port=/dev/ttyACM1 \
    --robot.id=magnus_follower

lerobot-calibrate \
    --teleop.type=so101_leader \
    --teleop.port=/dev/ttyACM0 \
    --teleop.id=magnus_leader

lerobot-teleoperate \
    --robot.type=so101_follower \
    --robot.port=/dev/ttyACM0 \
    --robot.id=magnus_follower \
    --teleop.type=so101_leader \
    --teleop.port=/dev/ttyACM1 \
    --teleop.id=magnus_leader

For MacOS:
lerobot-calibrate \
    --robot.type=so101_follower \
    --robot.port=$HOME/ports/follower \
    --robot.id=magnus_follower

lerobot-calibrate \
    --teleop.type=so101_leader \
    --teleop.port=$HOME/ports/leader  \
    --teleop.id=magnus_leader


lerobot-teleoperate \
          --robot.type=so101_follower \
          --robot.port=$HOME/ports/follower \
          --robot.id=magnus_follower \
          --teleop.type=so101_leader \
          --teleop.port=$HOME/ports/leader \
          --teleop.id=magnus_leader


lerobot-find-cameras opencv

xdg-open outputs/captured_images/opencv__dev_video4.png

lerobot-teleoperate \
    --robot.type=so101_follower \
    --robot.port=/dev/ttyACM1 \
    --robot.id=magnus_follower \
    --robot.cameras="{ front: {type: opencv, index_or_path: /dev/video4, width: 640, height: 480, fps: 30}}" \
    --teleop.type=so101_leader \
    --teleop.port=/dev/ttyACM0 \
    --teleop.id=magnus_leader \
    --display_data=true # open Rerun


For MacOS:
lerobot-teleoperate \
          --robot.type=so101_follower \
          --robot.port=$HOME/ports/follower \
          --robot.id=magnus_follower \
          --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \
          --teleop.type=so101_leader \
          --teleop.port=$HOME/ports/leader \
          --teleop.id=magnus_leader \
          --display_data=true # open Rerun

lerobot-record \
    --robot.type=so101_follower \
    --robot.port=/dev/ttyACM1 \
    --robot.id=magnus_follower \
    --robot.cameras="{ front: {type: opencv, index_or_path: /dev/video4, width: 640, height: 480, fps: 30}}" \
    --teleop.type=so101_leader \
    --teleop.port=/dev/ttyACM0 \
    --teleop.id=magnus_leader \
    --display_data=true \
    --dataset.repo_id=${HF_USER}/record-test \
    --dataset.num_episodes=5 \
    --dataset.single_task="Grab the cup then put it in the square" \
    --dataset.streaming_encoding=true \
    --dataset.encoder_threads=2

For MacOS:
lerobot-record \
          --robot.type=so101_follower \
          --robot.port=$HOME/ports/follower \
          --robot.id=magnus_follower \
          --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \
          --teleop.type=so101_leader \
          --teleop.port=$HOME/ports/leader \
          --teleop.id=magnus_leader \
          --display_data=true \
          --dataset.repo_id=$HF_USER/record-test \
          --dataset.num_episodes=5 \
          --dataset.single_task="Grab the black cube" \
          --dataset.streaming_encoding=true \
          --dataset.encoder_threads=2 \
          --dataset.episode_time_s=10 \
          --dataset.reset_time_s=10
lerobot-record \

                --robot.type=so101_follower \
                --robot.port=$HOME/ports/follower \
                --robot.id=magnus_follower \
                --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, phone: {type: opencv, index_or_path: /dev/video5, width: 640, height: 480, fps: 30}}" \
                --teleop.type=so101_leader \
                --teleop.port=$HOME/ports/leader \
                --teleop.id=magnus_leader \
                --display_data=true \
                --dataset.repo_id=$HF_USER/record \
                --dataset.num_episodes=5 \
                --dataset.single_task="Grab th
e cup" \
                --dataset.streaming_encoding=true \
                --dataset.encoder_threads=2 \
                --dataset.episode_time_s=120 \
                --dataset.reset_time_s=10
lerobot-record \
  --robot.type=so101_follower \
  --robot.port=$HOME/ports/follower \
  --robot.id=magnus_follower \
  --robot.cameras="{front: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}, phone: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30}}" \
  --teleop.type=so101_leader \
  --teleop.port=$HOME/ports/leader \
  --teleop.id=magnus_leader \
  --display_data=true \
  --dataset.repo_id="$HF_USER/record_20260719_171939" \
  --dataset.root="$HOME/.cache/huggingface/lerobot/$HF_USER/record_20260719_171939" \
  --dataset.num_episodes=3 \
  --dataset.single_task="Grab the cup then put it to the square" \
  --dataset.streaming_encoding=true \
  --dataset.encoder_threads=2 \
  --dataset.episode_time_s=120 \
  --dataset.reset_time_s=10 \
  --resume=false

3. Recording Parameters
Set the flow of data recording using command-line arguments:
--dataset.episode_time_s=60 Duration of each data recording episode (default: 60 seconds).
--dataset.reset_time_s=60 Duration for resetting the environment after each episode (default: 60 seconds).
--dataset.num_episodes=50 Total number of episodes to record (default: 50).
4. Keyboard Controls During Recording
Control the data recording flow using keyboard shortcuts:
Press Right Arrow (→): Early stop the current episode or reset time and move to the next.
Press Left Arrow (←): Cancel the current episode and re-record it.
Press Escape (ESC): Immediately stop the session, encode videos, and upload the dataset.
export HF_USER=vanessardgs

lerobot-replay \
    --robot.type=so101_follower \
    --robot.port=/dev/ttyACM1 \
    --robot.id=magnus_follower \
    --dataset.repo_id=rbalazs/pick_cup_new_20260813_192500
    --dataset.episode=0 # choose the episode you want to replay

For MacOS:
lerobot-replay \
          --robot.type=so101_follower \
          --robot.port=$HOME/ports/follower \
          --robot.id=magnus_follower \
          --dataset.repo_id=$HF_USER/record-test \
          --dataset.episode=0 # choose the episode you want to replay

Entre chaque lancements de replays, il faut supprimer le cache ! 
(bien vérifier que le chemin est bon)
rm -fr ~/.cache/huggingface/lerobot/hub/dataset*

lerobot-replay \
    --robot.type=so101_follower \
    --robot.port=/dev/ttyACM1 \
    --robot.id=magnus_follower \
    --dataset.repo_id=callmeeric5/record-cup \
    --dataset.episode=0 # choose the episode you want to replay



model :
https://huggingface.co/jhou/smolvla_pickplace

trained on :
https://huggingface.co/datasets/lerobot/svla_so101_pickplace

inference :
lerobot-record \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM1 \
  --robot.id=magnus_follower \
  --robot.cameras="{front: {type: opencv, index_or_path: /dev/video2, width: 640, height: 480, fps: 30}}" \
  --display_data=false \
  --dataset.repo_id=${HF_USER}/eval_pickplace \
  --dataset.single_task="Grasp a lego block and put it in the bin." \
  --dataset.num_episodes=1 \
  --dataset.episode_time_s=30 \
  --policy.path=jhou/smolvla_pickplace

https://huggingface.co/spaces/lerobot/visualize_dataset?path=%2Fcallmeeric5%2Frecord_20260719_171939%2Fepisode_14 

le training à lancer

Rename task : 
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets import dataset_tools

dataset = LeRobotDataset("callmeeric5/record-cup")
dataset_tools.modify_tasks(dataset, new_task="Pick up the cup and place it in the square")  # ancien texte → nouveau texte
dataset.push_to_hub()
test ordi debo

lerobot-record  --robot.type=so101_follower  --robot.port=/dev/ttyACM0  --robot.id=magnus_follower --robot.cameras="{front: {type: opencv, index_or_path: /dev/video3, width: 640, height: 480, fps: 30, fourcc: MJPG}, phone: {type: opencv, index_or_path: /dev/video2, width: 640, height: 480, fps: 30}}" --teleop.type=so101_leader --teleop.port=/dev/ttyACM1   --teleop.id=magnus_leader --display_data=true --dataset.repo_id="$HF_USER/left_right_cup" --dataset.root="$DATASET_ROOT" --dataset.num_episodes=2 --dataset.single_task="Grab the left cup then put it in the square" --dataset.streaming_encoding=true  --dataset.encoder_threads=2 --dataset.episode_time_s=120  --dataset.reset_time_s=10 --resume=true


--robot.cameras="{front: {type: opencv, index_or_path: /dev/video3, width: 640, height: 480, fps: 30, fourcc: MJPG}, phone: {type: opencv, index_or_path: /dev/video2, width: 640, height: 480, fps: 30}}"



























Policy Evaluation

pip install -U 'lerobot[smolvla]'
pip show lerobot    # >= 0.6.0

lerobot-rollout \
    --strategy.type=episodic \
    --policy.path=${HF_USER}/smolvla_pick_cup \
    --robot.type=so101_follower \
    --dataset.repo_id=${HF_USER}/eval_smolvla_pick_cup_left \
    --dataset.num_episodes=20 \
    --dataset.episode_time_s=30 \
    --dataset.reset_time_s=20 \
    --dataset.single_task="Grab the left cup then put in the square"


lerobot-rollout \
    --strategy.type=episodic \
    --policy.path=${HF_USER}/my_policy \
    --robot.type=so101_follower \
    --robot.port=/dev/ttyACM0 \
    --dataset.repo_id=${HF_USER}/my_eval_data \
    --dataset.root=./data/my_eval_data \
    --dataset.num_episodes=20 \
    --dataset.episode_time_s=30 \
    --dataset.reset_time_s=10 \
    --dataset.single_task="Pick up the red cube"


--strategy.reset_to_initial_position=true


lerobot-record \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyUSB0 \
  --robot.id=follower_so101 \
  --robot.cameras="{ phone: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}}" \
  --policy.path=$HF_USER/votre_smolvla_finetuned \
  --dataset.repo_id=$HF_USER/scratch_test \
  --dataset.single_task="Pick the left cup and put it in the square" \
  --dataset.num_episodes=3 \
  --dataset.episode_time_s=25 \
  --dataset.reset_time_s=10 \
  --dataset.push_to_hub=false


For the next recording session :
Put 20 or 25 seconds max for the episode length, so that we don’t need to press “next” button.
dimensions of the cameras : 

💡: script f

Setup config : 
the paper needs to be 1 Zihang’s phone away from the robot arm
the cups need to be brown and always in the same position (max 5 cm around this position)
the phone camera’s holder is on the left
orienter la pince vers le cup des le debut comme ca angle de front camera parfait



for the next training session : 
use wandb

same strategy
“20 diverse demos are worth more than 100 redundant ones.”


cd ~/.cache/huggingface/lerobot/calibration/

orbit analyze callmeeric5/left_right_cup --policy smolvla --detail

