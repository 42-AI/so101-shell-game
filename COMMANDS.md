lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=rbalazs/DamogranAllCupsFinal \
  --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.iphone": "observation.images.camera2"}' \
  --batch_size=32 \
  --steps=30000 \
  --policy.optimizer_lr=1e-4 \
  --policy.scheduler_warmup_steps=1000 \
  --policy.scheduler_decay_steps=30000 \
  --policy.device=cuda \
  --policy.use_amp=true \
  --policy.push_to_hub=true \
  --policy.repo_id="$HF_REPO" \
  --num_workers=8 \
  --save_freq=2500 \
  --log_freq=100 \
  --seed=1000 \
  --output_dir="$OUTPUT_DIR" \
  --job_name=smolvla_allcups \
  --wandb.enable=true \
  --save_checkpoint_to_hub=true \
  --wandb.disable_artifact=true &
TRAIN_PID=$!




lerobot-rollout \
  --strategy.type=base \
  --policy.path=rbalazs/smolvla_allcups \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=magnus_follower \
  --robot.cameras="{camera1: {type: opencv, index_or_path: /dev/video4, width: 640, height: 480, fps: 30}, camera2: {type: opencv, index_or_path: /dev/video6, width: 640, height: 480, fps: 30}}" \
  --task="Pick up the left cup and put it down" `# ou middle / right` \
  --duration=60 \
  --display_data=true


  lerobot-rollout \
  --strategy.type=base \
  --policy.path=rbalazs/smolvla_allcups \
  --robot.type=so101_follower \
  --robot.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B7B016645-if00 \
  --robot.id=magnus_follower \
  --robot.cameras="{camera1: {type: opencv, index_or_path: /dev/v4l/by-id/usb-icSpring_icspring_camera_20240307110322-video-index0, width: 640, height: 480, fps: 30}, camera2: {type: opencv, index_or_path: /dev/video6, width: 640, height: 480, fps: 30}}" \
  --task="Pick up the middle cup and put it down" \
  --duration=20 \
  --display_data=true



  lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=rbalazs/DamogranAllCupsTrim \
  --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.iphone": "observation.images.camera2"}' \
  --batch_size=32 \
  --steps=30000 \
  --policy.optimizer_lr=1e-4 \
  --policy.scheduler_warmup_steps=1000 \
  --policy.scheduler_decay_steps=30000 \
  --policy.device=cuda \
  --policy.use_amp=true \
  --policy.push_to_hub=true \
  --policy.repo_id=rbalazs/smolvla_allcups \
  --num_workers=8 \
  --save_freq=2500 \
  --log_freq=100 \
  --seed=1000 \
  --output_dir=outputs/train/smolvla_allcups \
  --job_name=smolvla_allcups \
  --wandb.enable=true \
  --wandb.disable_artifact=true \
  --save_checkpoint_to_hub=true

  lerobot-train \
  --config_path=outputs/train/smolvla_allcups/checkpoints/last/pretrained_model/train_config.json \
  --resume=true \
  --save_checkpoint_to_hub=false



  lerobot-rollout \
  --strategy.type=episodic \
  --policy.path=rbalazs/smolvla_allcups \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=magnus_follower \
  --robot.cameras="{camera1: {type: opencv, index_or_path: /dev/video4, width: 640, height: 480, fps: 30}, camera2: {type: opencv, index_or_path: /dev/video6, width: 640, height: 480, fps: 30}}" \
  --dataset.repo_id=${HF_USER}/rollout_smolvla_allcups \
  --dataset.single_task="Pick up the left cup and put it down" \
  --dataset.num_episodes=10 \
  --dataset.episode_time_s=60 \
  --dataset.reset_time_s=15 \
  --display_data=true


  La mémoire augmente de façon linéaire : environ 1,6 Go fixes, plus environ 210 Mo par exemple du batch. Le chiffre pour 64 est une extrapolation, pas une mesure, mais la courbe est très régulière. Ça colle avec ton crash : à 11,5 Go, tu étais à peu près aux trois quarts de ce qu'il fallait.

Avec tes 12 Go, le batch 32 passe avec environ 3,5 Go de marge. C'est pour ça que batch 32 avec --accelerator.gradient_accumulation.steps=2 est la bonne option pour avoir un batch effectif de 64. Autre repère utile : à batch 32, un step prenait environ 1,4 s, donc 40 000 micro-steps font à peu près 15 h.

for POS in left middle right; do
  lerobot-rollout \
    --strategy.type=episodic \
    --policy.path=rbalazs/smolvla_allcups \
    --robot.type=so101_follower \
    --robot.port=/dev/ttyACM0 \
    --robot.id=magnus_follower \
    --robot.cameras="{camera1: {type: opencv, index_or_path: /dev/video4, width: 640, height: 480, fps: 30}, camera2: {type: opencv, index_or_path: /dev/video6, width: 640, height: 480, fps: 30}}" \
    --dataset.repo_id=rbalazs/rollout_smolvla_allcups_${POS} \
    --dataset.single_task="Pick up the ${POS} cup and put it down" \
    --dataset.num_episodes=10 \
    --dataset.episode_time_s=60 \
    --dataset.reset_time_s=15 \
    --display_data=true
done




lerobot-record \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=magnus_follower \
  --robot.cameras="{front: {type: opencv, index_or_path: 4, width: 640, height: 480, fps: 30}, iphone: {type: opencv, index_or_path: 6, width: 640, height: 480, fps: 30}}" \
  --teleop.type=so101_leader \
  --teleop.port=/dev/ttyACM1 \
  --teleop.id=magnus_leader \
  --display_data=true \
  --dataset.repo_id="$HF_USER/RightCupLabinno" \
  --dataset.root="$HOME/.cache/huggingface/lerobot/$HF_USER/RightCupLabinno" \
  --dataset.num_episodes=30 \
  --dataset.single_task="Pick up the right cup and put it down" \
  --dataset.streaming_encoding=true \
  --dataset.encoder_threads=2 \
  --dataset.episode_time_s=60 \
  --dataset.reset_time_s=60 \
  --resume=false \
  --dataset.push_to_hub=true