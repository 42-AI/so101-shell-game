# Deux iPhones DroidCam → `/dev/video6` et `/dev/video8`

Ce guide décrit le setup qui marche pour exposer **deux iPhones USB** comme deux caméras V4L2 distinctes, en **640×480 @ 30 FPS**, pour `lerobot-record` / `lerobot-rollout`.

Le client DroidCam OBS (`./droidcam`) n’écrit qu’**un seul** flux. Il faut donc le laisser fermé et router chaque iPhone avec `iproxy` + `ffmpeg`.

## Prérequis

- Deux iPhones avec l’app **DroidCam** ouverte, branchés en USB, ordinateur autorisé
- Environnement conda `lerobot` (pour `ffmpeg`)
- Paquets :

```bash
sudo apt install -y libimobiledevice-utils libusbmuxd-tools
```

## 1. Créer deux ports virtuels

Si `v4l2loopback` est déjà chargé, DroidCam le bloque souvent. Ferme le client puis recharge le module :

```bash
pkill droidcam
sudo modprobe -r v4l2loopback
sudo modprobe v4l2loopback devices=2 video_nr=6,8 card_label="DroidCam1,DroidCam2" exclusive_caps=1
```

Vérifie :

```bash
ls /dev/video6 /dev/video8
```

Si `modprobe: FATAL: Module v4l2loopback is in use`, un processus tient encore `/dev/video6` (souvent `./droidcam`). Tue-le avec `pkill droidcam` puis réessaie.

## 2. Identifier les iPhones

```bash
idevice_id -l
```

Exemple (à remplacer par tes UUID) :

```
00008150-000C2D663AC0401C
00008101-000E4DD001C2001E
```

## 3. Pont USB (`iproxy`)

**Deux terminaux**, à laisser ouverts. `waiting for connection` est normal tant que `ffmpeg` n’est pas lancé.

Terminal 1 :

```bash
iproxy 4747 4747 -u 00008150-000C2D663AC0401C
```

Terminal 2 :

```bash
iproxy 4748 4747 -u 00008101-000E4DD001C2001E
```

Ne relance **pas** le client OBS `./droidcam` : un seul programme peut lire chaque iPhone. Sinon DroidCam répond `DroidCam is Busy`.

## 4. Pousser chaque flux vers un port V4L2

Les iPhones envoient du **1280×720**. LeRobot refuse de forcer 640×480 sur un v4l2loopback : le format est fixé par `ffmpeg`, pas par OpenCV. Il faut donc **redimensionner dans ffmpeg**.

Sur iOS, le flux est `/video` (pas `/mjpegfeed`, qui renvoie 404).

**Deux autres terminaux.** Les apps DroidCam restent ouvertes sur les iPhones.

Terminal 3 :

```bash
conda activate lerobot
ffmpeg -i http://127.0.0.1:4747/video -vf scale=640:480 -r 30 -pix_fmt yuyv422 -f v4l2 /dev/video6
```

Terminal 4 :

```bash
conda activate lerobot
ffmpeg -i http://127.0.0.1:4748/video -vf scale=640:480 -r 30 -pix_fmt yuyv422 -f v4l2 /dev/video8
```

Quand ça marche :

- `iproxy` affiche `New connection for 4747->4747` (ou `4748->4747`)
- `ffmpeg` affiche `frame=` qui augmente

Si une image est inversée (mauvais iPhone sur le mauvais port), échange les UUID dans les commandes `iproxy`.

## 5. Vérifier

```bash
conda activate lerobot
lerobot-find-cameras opencv
```

`/dev/video6` et `/dev/video8` doivent afficher **Width: 640**, **Height: 480**, **Fps: 30**. Les captures sont dans `outputs/captured_images/`.

## 6. Utiliser dans LeRobot

Garde les quatre terminaux (`iproxy` × 2, `ffmpeg` × 2) ouverts pendant l’enregistrement ou le rollout.

```bash
--robot.cameras="{phone: {type: opencv, index_or_path: /dev/video6, width: 640, height: 480, fps: 30}, side: {type: opencv, index_or_path: /dev/video8, width: 640, height: 480, fps: 30}}"
```

Ne demande pas `fps: 20` : les loopbacks sortent du 30 FPS, LeRobot plante si le FPS demandé ne correspond pas.

## Dépannage

| Symptôme | Cause | Action |
|---|---|---|
| `waiting for connection` | `iproxy` attend un client | Normal. Lance `ffmpeg`. |
| `DroidCam is Busy` / page HTML | Le client `./droidcam` tient déjà l’iPhone | `pkill droidcam` |
| `404 Not Found` sur `/mjpegfeed` | Chemin Android, pas iOS | Utilise `/video` |
| `failed to set capture_width=640 (actual_width=1280)` | `ffmpeg` écrit du 1280×720 | Relance avec `-vf scale=640:480` |
| `Module v4l2loopback is in use` | DroidCam ou `ffmpeg` tient le device | `pkill droidcam` / `Ctrl+C` sur ffmpeg, puis `modprobe -r` |
| `Connection refused` | App fermée ou USB non actif | Ouvre DroidCam sur l’iPhone, câble USB, ordinateur de confiance |

Optionnel : dans l’app DroidCam, passer la résolution à 640×480 réduit la bande passante USB. `-vf scale=640:480` reste nécessaire pour que LeRobot accepte le format.
