#!/usr/bin/env bash
# Duplicate the DroidCam camera (/dev/video6) to /dev/video20 and /dev/video21,
# so that two programs can read its image at the same time.
# Usage: ./scripts/dup_droidcam.sh   (keep the terminal open, Ctrl+C to stop)
# Run it again after every reboot. DroidCam must already be running.
set -euo pipefail

SRC=/dev/video6
COPIES=(20 21)
DIR="$(cd "$(dirname "$0")" && pwd)"

if [ ! -e "$SRC" ]; then
  echo "Error: $SRC not found. Start DroidCam first." >&2
  exit 1
fi

# Create only the missing copies (asks for the sudo password)
missing=()
for n in "${COPIES[@]}"; do
  [ -e "/dev/video$n" ] || missing+=("$n")
done
if [ ${#missing[@]} -gt 0 ]; then
  sudo /usr/bin/python3 -I "$DIR/v4l2lb_add.py" "${missing[@]}"
fi

# Two copies at the same time would get in each other's way
if pgrep -f "ffmpeg.*-i $SRC" >/dev/null; then
  echo "An ffmpeg copy of $SRC is already running, nothing to do." >&2
  exit 1
fi

outputs=()
for n in "${COPIES[@]}"; do
  outputs+=(-map 0:v -c:v rawvideo -pix_fmt yuyv422 -f v4l2 "/dev/video$n")
done

echo "Copying $SRC to /dev/video${COPIES[0]} and /dev/video${COPIES[1]} (Ctrl+C to stop)"
exec /usr/bin/ffmpeg -hide_banner -loglevel warning \
  -f v4l2 -input_format yuyv422 -i "$SRC" "${outputs[@]}"
