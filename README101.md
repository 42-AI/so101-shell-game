# README 101

Ce fichier est la version courte et pratique pour démarrer rapidement avec le projet Robotical.

## 1) Préparer l’environnement

Si tu utilises conda :

```bash
conda create -n lerobot python=3.13 -y
conda activate lerobot
pip install uv
uv sync
```

Si tu as déjà un environnement, il suffit de faire :

```bash
conda activate lerobot
uv sync
```

---

## 2) Trouver les ports des bras

```bash
lerobot-find-port
```

Ensuite donne les droits sur les ports USB :

```bash
sudo chmod 666 /dev/ttyACM0
sudo chmod 666 /dev/ttyACM1
```

Exemple de config souvent utilisée :
- Leader : `/dev/ttyACM0`
- Follower : `/dev/ttyACM1`

---

## 3) Calibration

Calibration du follower :

```bash
lerobot-calibrate \
    --robot.type=so100_follower \
    --robot.port=/dev/ttyACM1 \
    --robot.id=magnus_follower
```

Calibration du leader :

```bash
lerobot-calibrate \
    --teleop.type=so100_leader \
    --teleop.port=/dev/ttyACM0 \
    --teleop.id=magnus_leader
```

---

## 4) Téléopération

Pour contrôler le bras avec le leader :

```bash
lerobot-teleoperate \
    --robot.type=so100_follower \
    --robot.port=/dev/ttyACM1 \
    --robot.id=magnus_follower \
    --teleop.type=so100_leader \
    --teleop.port=/dev/ttyACM0 \
    --teleop.id=magnus_leader
```

---

## 5) Lancer l’agent IA dans l’interface

```bash
uv run streamlit run ui/chat_interface.py
```

Si tu veux forcer le mode CPU :

```bash
uv run streamlit run ui/chat_interface.py -- --cpu
```

> Le `--` est important : il sert à passer les arguments à notre projet et non à Streamlit.

---

## 6) Trouver les caméras

```bash
lerobot-find-cameras opencv
```

---

## 7) Enregistrer un dataset

Commande minimale :

```bash
lerobot-record \
    --robot.type=so100_follower \
    --robot.port=/dev/ttyACM1 \
    --robot.id=magnus_follower \
    --robot.cameras="{ side: {type: opencv, index_or_path: /dev/video4, width: 640, height: 480, fps: 30}, phone: {type: opencv, index_or_path: /dev/video6, width: 640, height: 480, fps: 30} }" \
    --teleop.type=so100_leader \
    --teleop.port=/dev/ttyACM0 \
    --teleop.id=magnus_leader \
    --display_data=true \
    --dataset.repo_id=rbalazs/magnus_so100_dataset \
    --dataset.num_episodes=10 \
    --dataset.single_task="Grab the object and place it in the bowl" \
    --dataset.streaming_encoding=true
```

Touches pendant l’enregistrement :
- Flèche droite : enregistrer l’épisode et passer au suivant
- Flèche gauche : supprimer l’épisode et recommencer
- Échap : arrêter et encoder les vidéos

---

## 8) Lancer un rollout / politique

Exemple simple :

```bash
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
```

---

## 9) Commande ultra rapide pour démarrer

Si tu veux la version la plus courte :

```bash
conda activate lerobot
uv sync
lerobot-find-port
lerobot-calibrate --robot.type=so100_follower --robot.port=/dev/ttyACM1 --robot.id=magnus_follower
lerobot-calibrate --teleop.type=so100_leader --teleop.port=/dev/ttyACM0 --teleop.id=magnus_leader
lerobot-teleoperate --robot.type=so100_follower --robot.port=/dev/ttyACM1 --robot.id=magnus_follower --teleop.type=so100_leader --teleop.port=/dev/ttyACM0 --teleop.id=magnus_leader
uv run streamlit run ui/chat_interface.py
```

---

## 10) Astuce

Si une commande ne marche pas, vérifie d’abord :
- le bon port USB,
- la bonne session conda active,
- les permissions sur `/dev/ttyACM*`,
- la présence des caméras avec `lerobot-find-cameras opencv`.

C’est le minimum vital pour faire tourner le projet sans se perdre dans les détails.
