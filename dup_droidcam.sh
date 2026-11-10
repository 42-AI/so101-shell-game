#!/usr/bin/env bash
# Dédouble la caméra DroidCam (/dev/video6) vers /dev/video20 et /dev/video21,
# pour que deux programmes puissent lire son image en même temps.
# Usage : ./dup_droidcam.sh   (laisser le terminal ouvert, Ctrl+C pour arrêter)
# À relancer après chaque redémarrage. DroidCam doit déjà tourner.
set -euo pipefail

SRC=/dev/video6
COPIES=(20 21)
DIR="$(cd "$(dirname "$0")" && pwd)"

if [ ! -e "$SRC" ]; then
  echo "Erreur : $SRC introuvable. Lance DroidCam d'abord." >&2
  exit 1
fi

# Crée seulement les copies qui manquent (demande le mot de passe sudo)
missing=()
for n in "${COPIES[@]}"; do
  [ -e "/dev/video$n" ] || missing+=("$n")
done
if [ ${#missing[@]} -gt 0 ]; then
  sudo /usr/bin/python3 -I "$DIR/v4l2lb_add.py" "${missing[@]}"
fi

# Deux copies en même temps se gêneraient
if pgrep -f "ffmpeg.*-i $SRC" >/dev/null; then
  echo "Une copie ffmpeg de $SRC tourne déjà, rien à faire." >&2
  exit 1
fi

outputs=()
for n in "${COPIES[@]}"; do
  outputs+=(-map 0:v -c:v rawvideo -pix_fmt yuyv422 -f v4l2 "/dev/video$n")
done

echo "Copie de $SRC vers /dev/video${COPIES[0]} et /dev/video${COPIES[1]} (Ctrl+C pour arrêter)"
exec /usr/bin/ffmpeg -hide_banner -loglevel warning \
  -f v4l2 -input_format yuyv422 -i "$SRC" "${outputs[@]}"
