# so101_ball_pick — pick-and-place déterministe pour LeRobot SO-101

Pipeline classique, sans apprentissage :

```
caméra overhead → OpenCV (HSV) → homographie image→table → pose robot
    → IK / MoveIt 2 → pick & place → vérification visuelle
```

**Unités internes : mètres, radians, secondes.** Les millimètres n'apparaissent
que dans l'affichage des rapports d'erreur de calibration. Le repère de sortie
est celui configuré dans `config/robot.yaml → base_frame` (`base_link` par défaut).

---

## État du projet

| Composant | État |
|---|---|
| Caméra USB, détection, homographie, workspace, machine à états, vérification | **Opérationnel**, 101 tests passent |
| `MockRobot` + mode dry-run | **Opérationnel** |
| `MoveItRobot` | **Adaptateur à compléter** — voir la section dédiée |
| Caméra poignet, carré cible dynamique (ArUco) | Points d'extension V2, déclarés, non implémentés |

Les valeurs que je ne pouvais pas deviner (noms de topics/joints/frames, groupe
MoveIt, orientations de préhension, limites de la table) sont **toutes** dans
`config/`, marquées `TODO`. Aucune n'est codée en dur ailleurs.

---

## Installation

```bash
cd so101_ball_pick
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Si tu comptes utiliser MoveIt, `rclpy` vient d'apt et non de pip : crée le venv
avec `--system-site-packages` et source ton workspace ROS 2 avant.

Vérifie l'installation :

```bash
python3 -m pytest -q          # 101 tests, aucun matériel requis
```

---

## Mise en route, dans l'ordre

Les étapes sont volontairement séquentielles : chacune valide la précédente.
Ne saute pas la 4.

### 1. Régler la détection couleur

```bash
python3 scripts/detect_ball_debug.py --tune
```

Curseurs HSV en direct, deux fenêtres (image annotée + masque binaire).
Touches : `q`/`ESC` quitter, `s` sauvegarder, `p` imprimer la config,
`espace` geler l'image.

Quand la balle est détectée de façon stable et rien d'autre, appuie sur `p` et
recopie le bloc affiché dans `config/vision.yaml → detector.hsv_ranges`.

> Le rouge occupe **deux** intervalles de teinte (autour de H=0 et H=179 en
> convention OpenCV). Les deux sont fournis par défaut : n'en supprime pas un.

Fige aussi ta caméra **maintenant** : position, résolution, focus. Tout
changement ultérieur invalide la calibration de l'étape 3.

### 2. Relever les points de calibration

```bash
python3 scripts/detect_ball_debug.py --pick-points
```

Clic gauche sur un point de la table → ses coordonnées pixel s'affichent.

Pour chacun de ces points, amène la pointe de la pince exactement au même
endroit et lis la pose robot :

```bash
ros2 run tf2_ros tf2_echo base_link <ton_end_effector_link>
```

Reporte les deux dans un fichier construit sur
`config/calibration_points.example.yaml`. **9 à 16 points en grille**, coins
inclus — avec seulement 4 points au centre, l'erreur explose sur les bords.

### 3. Calculer l'homographie

```bash
python3 scripts/calibrate_homography.py --points config/mes_points.yaml
```

Le script affiche l'erreur par point (inlier / outlier) puis moyenne, médiane,
RMS et maximum, en mètres **et** en millimètres, et **échoue** si le RMS dépasse
`--max-rms-mm` (5 mm par défaut). Il refuse aussi les points colinéaires et un
fichier dont les unités ne sont pas des mètres.

Sortie : `calib/homography.npy` + `calib/homography.yaml` (métriques incluses).

### 4. Valider avant de bouger

```bash
# lecture seule : affiche la cible en mètres, ne commande rien
python3 scripts/validate_calibration.py

# approche AU-DESSUS du point, à z_safe, après confirmation explicite
python3 scripts/validate_calibration.py --allow-motion --robot mock
```

Ce script **ne descend jamais** vers la table, aucune option ne le permet.
Mesure l'écart entre la pointe de la pince et la balle :
un décalage constant = erreur d'origine de repère ; un écart qui croît vers les
bords = homographie à refaire avec plus de points dans les coins.

### 5. Configurer la géométrie et la sécurité

Renseigne `config/workspace.yaml` (limites XY mesurées, `z_safe`, `z_grasp`,
`z_release`, poses home/safe) et `config/pick_place.yaml` (orientations de
préhension et de dépôt, centre du carré, polygone du carré dans l'image).

`z_grasp` = épaisseur table→TCP au contact + rayon de la balle. Mesure-le, ne
le devine pas.

### 6. Exécuter

```bash
# dry-run : toute la logique tourne, aucune commande n'est envoyée
python3 scripts/run_pick_place.py --robot mock

# exécution réelle, un cycle, après confirmation clavier
python3 scripts/run_pick_place.py --robot moveit --execute --cycles 1
```

Sans `--execute`, le script est en dry-run. C'est le défaut, pas une option.

---

## Arborescence

```
so101_ball_pick/
├── README.md
├── requirements.txt
├── pytest.ini
├── config/
│   ├── robot.yaml                      # frames, groupe MoveIt, pince   [TODO]
│   ├── vision.yaml                     # caméra, HSV, stabilisation
│   ├── workspace.yaml                  # limites, hauteurs, vitesses    [TODO]
│   ├── calibration_points.example.yaml # protocole + exemple
│   └── pick_place.yaml                 # orientations, carré, timings   [TODO]
├── scripts/
│   ├── _bootstrap.py                   # ajoute src/ au sys.path
│   ├── calibrate_homography.py         # aucun mouvement
│   ├── detect_ball_debug.py            # aucun mouvement
│   ├── validate_calibration.py         # mouvement seulement si --allow-motion
│   └── run_pick_place.py               # dry-run par défaut
├── src/so101_ball_pick/
│   ├── types.py            # BallDetection, Pose6D, VerificationStatus…
│   ├── config.py           # chargement YAML, cohérence des frames
│   ├── logger.py           # console + journal JSONL rejouable
│   ├── camera.py           # UsbCamera (+ point d'extension ROS 2)
│   ├── ball_detector.py    # HSV, morpho, contours, TemporalStabilizer
│   ├── homography.py       # fit RANSAC, métriques, refus de calibration
│   ├── workspace.py        # zone, hauteurs, descentes, vitesses
│   ├── robot_interface.py  # contrat abstrait
│   ├── mock_robot.py       # sans matériel
│   ├── moveit_robot.py     # adaptateur MoveIt 2               [À COMPLÉTER]
│   ├── gripper.py          # pince isolée du bras
│   ├── verifier.py         # VERIFIED / FAILED / UNCERTAIN
│   └── state_machine.py    # les 13 étapes du cycle
└── tests/                  # 101 tests, sans caméra ni robot
```

---

## Garde-fous de sécurité

Ils sont concentrés dans `workspace.py` et `state_machine.py`, et testés :

- **Pas de calibration valide → pas de mouvement.** `load_homography()` refuse
  un fichier absent, une matrice dégénérée, ou un RMS au-dessus du seuil.
- **Toute cible est validée avant la moindre commande.** Hors zone →
  `TARGET_OUT_OF_WORKSPACE`, aucun mouvement, message explicite.
- **Tout déplacement XY se fait à `z_safe`**, jamais à une autre hauteur.
- **Toute descente est verticale, lente et bornée** par `max_descent_m`.
- **Vitesses écrêtées** par `max_speed_scale`, quelle que soit la demande.
- **Jamais de retry infini** : `max_retries` est fini et vérifié au chargement.
- **Retour en pose sûre sur erreur**, et si la remontée elle-même échoue :
  `stop()` immédiat plutôt qu'un déplacement XY qui traînerait sur la table.
- **Prise ratée → on ne va pas au carré.** Pas de transport à vide, pas de
  nouvelle tentative sans repasser par une pose sûre.

---

## Vérification visuelle

Trois issues distinctes, jamais deux :

| Issue | Signification |
|---|---|
| `VERIFIED` | zone visible **et** conclusion nette |
| `FAILED` | zone visible **et** conclusion contraire |
| `UNCERTAIN` | zone occultée, ou frames contradictoires |

Le piège classique — « la balle n'est plus détectée, donc elle est dans la
pince » — est traité explicitement : `verifier.py` mesure la luminance de la
zone source par rapport à l'image entière et renvoie `UNCERTAIN` si le bras
masque la scène, au lieu de conclure à tort. Par défaut,
`accept_uncertain_grasp: false` interrompt le cycle dans ce cas.

---

## Ce qu'il reste à faire côté MoveIt

`src/so101_ball_pick/moveit_robot.py` est fonctionnel dans sa structure
(validation, gestion des plans vides, échecs IK, timeouts, journalisation) mais
contient des appels marqués `# >>> ADAPTER <<<` que **je ne peux pas garantir**
sans connaître ta distribution : l'API `moveit_py` diffère entre Humble, Iron,
Jazzy et Rolling, et le paquet n'est pas toujours installé.

```bash
grep -n "ADAPTER" src/so101_ball_pick/moveit_robot.py
```

Les cinq zones concernées :

1. `connect()` — construction de `MoveItPy` (souvent un `config_dict` issu de
   `MoveItConfigsBuilder`).
2. `move_to_pose()` — signature de `plan()` et passage des facteurs de
   vitesse/accélération.
3. `move_cartesian_vertical()` — idéalement `compute_cartesian_path` pour une
   vraie ligne droite ; le repli actuel garde X, Y et l'orientation.
4. `get_current_pose()` — alternative robuste : un lookup TF2
   `base_frame → end_effector_link`, indépendant de la version de MoveIt.
5. `stop()` — l'arrêt réel de ton contrôleur (annulation de l'action
   `FollowJointTrajectory`, ou `/servo_node/stop_servo`).

Si ton stack n'est pas MoveIt du tout, tu n'as **rien** à réécrire ailleurs :
implémente les neuf méthodes de `RobotInterface` dans une nouvelle classe et
passe-la à `PickPlaceStateMachine`. La vision ne connaît que ce contrat.

Commandes pour trouver les valeurs manquantes de `config/robot.yaml` :

```bash
ros2 topic echo /joint_states --once                     # noms des joints
ros2 param get /move_group robot_description_semantic    # groupes de planif.
ros2 run tf2_tools view_frames                           # noms des frames
ros2 action list -t | grep -i gripper                    # interface pince
ros2 control list_controllers
```

---

## Extensions V2 prévues

Les points d'extension existent déjà, aucune refonte ne sera nécessaire :

- **Caméra poignet** : `WristCameraVerifier` et `CompositeVerifier` sont dans
  `verifier.py`. Il faudra sa propre calibration et ses propres seuils HSV,
  l'éclairage y étant très différent du zénithal.
- **Carré cible dynamique (ArUco/AprilTag)** : passe un `target_provider`
  (callable `() -> TablePoint`) à `PickPlaceStateMachine`. Le cycle ne change
  pas. Le squelette de config est dans `pick_place.yaml → target_square.aruco`.
- **Source d'images ROS 2** : `Ros2ImageCamera` dans `camera.py`, sélectionnée
  par `vision.yaml → camera.backend: ros2`.

---

## Débogage

Chaque exécution écrit un journal JSONL dans `outputs/logs/run_<date>.jsonl` :
transitions d'état, poses demandées, résultats de vérification, causes d'échec.

```bash
# suivre les transitions d'état d'un run
grep state_transition outputs/logs/run_*.jsonl | tail -20

# retrouver tous les refus de workspace
grep TARGET_OUT_OF_WORKSPACE outputs/logs/*.jsonl
```

Les causes d'échec sont des identifiants stables (`FailureReason`), pensés pour
être grepés : `NO_BALL_DETECTED`, `DETECTION_UNSTABLE`,
`TARGET_OUT_OF_WORKSPACE`, `CALIBRATION_INACCURATE`, `MOTION_FAILED`,
`GRASP_NOT_VERIFIED`, `PLACE_NOT_VERIFIED`.
