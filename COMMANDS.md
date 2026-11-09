# Commandes Magnus (SO101)

Matériel :
- **Follower** : `/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B7B016645-if00`
- **Leader** : `/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B41532518-if00`
- **Caméra `front`** : `/dev/v4l/by-id/usb-icSpring_icspring_camera_20240307110322-video-index0`
- **Caméra `iphone`** : `/dev/video6` (DroidCam)
- **Copies de `iphone`** : `/dev/video20` et `/dev/video21` (voir « Dupliquer la caméra DroidCam »)

Les chemins `by-id` ne changent pas quand on rebranche les câbles, contrairement à `/dev/ttyACM*` et `/dev/videoN`.

## À exécuter au tout début

```bash
export HF_USER=rbalazs
hf auth login
wandb login
```

## Dupliquer la caméra DroidCam (`/dev/video20` et `/dev/video21`)

Pour que deux programmes lisent l'image de DroidCam en même temps. À refaire après chaque redémarrage. DroidCam doit déjà tourner.

1. Créer les deux périphériques (sans couper DroidCam) :

```bash
sudo /usr/bin/python3 -I v4l2lb_add.py 20 21
```

2. Lancer la copie (laisser le terminal ouvert, `Ctrl+C` pour arrêter) :

```bash
/usr/bin/ffmpeg -hide_banner -loglevel warning -f v4l2 -input_format yuyv422 -i /dev/video6 \
  -map 0:v -c:v rawvideo -pix_fmt yuyv422 -f v4l2 /dev/video20 \
  -map 0:v -c:v rawvideo -pix_fmt yuyv422 -f v4l2 /dev/video21
```

3. Vérifier (`q` pour fermer une fenêtre) :

```bash
ffplay -window_title video20 -f v4l2 /dev/video20 &
ffplay -window_title video21 -left 700 -f v4l2 /dev/video21 &
```

## Téléopérer (pour tester les bras)

```bash
lerobot-teleoperate \
  --robot.type=so101_follower \
  --robot.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B7B016645-if00 \
  --robot.id=magnus_follower \
  --teleop.type=so101_leader \
  --teleop.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B41532518-if00 \
  --teleop.id=magnus_leader \
  --display_data=true
```

## Enregistrer des épisodes

Changer `repo_id`, `root`, `num_episodes` et `single_task` (`left` / `middle` / `right`).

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
  --dataset.repo_id=${HF_USER}/MonDataset \
  --dataset.root=$HOME/.cache/huggingface/lerobot/${HF_USER}/MonDataset \
  --dataset.num_episodes=10 \
  --dataset.single_task="Pick up the left cup and put it down" \
  --dataset.streaming_encoding=true \
  --dataset.encoder_threads=2 \
  --dataset.episode_time_s=60 \
  --dataset.reset_time_s=60 \
  --resume=false \
  --dataset.push_to_hub=true
```

Pour ajouter des épisodes à un dataset existant : `--resume=true`. Dans ce cas, `--dataset.num_episodes` est le nombre d'épisodes **ajoutés**, pas le total.

## Push le dataset sur le hub (si oublié)

```bash
python -c "
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset('rbalazs/MonDataset', root='$HOME/.cache/huggingface/lerobot/rbalazs/MonDataset')
print('Episodes:', ds.meta.total_episodes)
ds.push_to_hub()
"
```

## Merger des datasets

```bash
lerobot-edit-dataset \
  --new_repo_id=${HF_USER}/MonDataset_all \
  --operation.type=merge \
  --operation.repo_ids="['rbalazs/MonDataset_1', 'rbalazs/MonDataset_2']" \
  --push_to_hub=true
```

## Entraîner SmolVLA

Tout est push sur le hub (policy et checkpoints), donc on peut reprendre l'entraînement plus tard.

```bash
lerobot-train \
  --dataset.repo_id=${HF_USER}/MonDataset_all \
  --policy.path=lerobot/smolvla_base \
  --policy.device=cuda \
  --policy.use_amp=true \
  --policy.scheduler_decay_steps=40000 \
  --policy.push_to_hub=true \
  --policy.repo_id=${HF_USER}/smolvla_mamodel \
  --save_checkpoint_to_hub=true \
  --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.iphone": "observation.images.camera2"}' \
  --batch_size=32 \
  --num_workers=8 \
  --steps=40000 \
  --save_freq=5000 \
  --log_freq=100 \
  --output_dir=outputs/train/smolvla_mamodel \
  --job_name=smolvla_mamodel \
  --wandb.enable=true \
  --wandb.disable_artifact=true
```

- Pour fine-tuner un modèle déjà entraîné, remplacer `--policy.path` par ce modèle (ex. `rbalazs/smolvla_allcups`) et réduire `--steps` (ex. 16000).
- Mémoire GPU : environ 1,6 Go + 210 Mo par élément du batch. Avec 12 Go, `--batch_size=32` passe. Pour un batch effectif de 64, ajouter `--accelerator.gradient_accumulation.steps=2`.

Reprendre un entraînement interrompu :

```bash
lerobot-train \
  --config_path=outputs/train/smolvla_mamodel/checkpoints/last/pretrained_model/train_config.json \
  --resume=true
```

## Publier un checkpoint sur le hub

Pour utiliser le chemin du hub dans `lerobot-rollout` :

```bash
hf upload ${HF_USER}/smolvla_mamodel outputs/train/smolvla_mamodel/checkpoints/last/pretrained_model . \
  --commit-message "SmolVLA - last checkpoint"
```

## Inférence

```bash
lerobot-rollout \
  --strategy.type=base \
  --policy.path=${HF_USER}/smolvla_mamodel \
  --robot.type=so101_follower \
  --robot.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B7B016645-if00 \
  --robot.id=magnus_follower \
  --robot.cameras="{front: {type: opencv, index_or_path: /dev/v4l/by-id/usb-icSpring_icspring_camera_20240307110322-video-index0, width: 640, height: 480, fps: 30}, iphone: {type: opencv, index_or_path: /dev/video6, width: 640, height: 480, fps: 30}}" \
  --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.iphone": "observation.images.camera2"}' \
  --task="Pick up the left cup and put it down" \
  --duration=60 \
  --display_data=true
```

## Évaluation (10 épisodes par position, enregistrés sur le hub)

```bash
for POS in left middle right; do
  lerobot-rollout \
    --strategy.type=episodic \
    --policy.path=${HF_USER}/smolvla_mamodel \
    --robot.type=so101_follower \
    --robot.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B7B016645-if00 \
    --robot.id=magnus_follower \
    --robot.cameras="{front: {type: opencv, index_or_path: /dev/v4l/by-id/usb-icSpring_icspring_camera_20240307110322-video-index0, width: 640, height: 480, fps: 30}, iphone: {type: opencv, index_or_path: /dev/video6, width: 640, height: 480, fps: 30}}" \
    --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.iphone": "observation.images.camera2"}' \
    --dataset.repo_id=${HF_USER}/rollout_smolvla_mamodel_${POS} \
    --dataset.single_task="Pick up the ${POS} cup and put it down" \
    --dataset.num_episodes=10 \
    --dataset.episode_time_s=20 \
    --dataset.reset_time_s=5 \
    --display_data=true
done
```


~/miniforge3/envs/lerobot/bin/ffplay -fflags nobuffer -flags low_delay -framedrop
-f v4l2 -input_format yuyv422 -video_size 640x480 -i /dev/video4