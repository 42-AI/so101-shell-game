#!/usr/bin/env bash
# Copy the DroidCam (iPhone) feed to two virtual cameras so the agent
# and lerobot-rollout can read it at the same time:
#   /dev/video20 -> agent (YOLO)      /dev/video21 -> lerobot-rollout
#
# The two devices must exist first (once per boot, DroidCam closed):
#   sudo modprobe -r v4l2loopback
#   sudo modprobe v4l2loopback devices=3 video_nr=4,20,21 exclusive_caps=1,0,0 \
#     card_label="DroidCam Virtual Camera,iPhone agent,iPhone policy"
set -euo pipefail

AGENT_DEV=${AGENT_DEV:-/dev/video20}
POLICY_DEV=${POLICY_DEV:-/dev/video21}
SIZE=${SIZE:-640x480}

# Find DroidCam by name: its /dev/videoN number changes between boots.
SRC=${SRC:-}
if [[ -z "$SRC" ]]; then
    for f in /sys/class/video4linux/video*/name; do
        if [[ "$(cat "$f")" == "DroidCam Virtual Camera" ]]; then
            SRC=/dev/$(basename "$(dirname "$f")")
            break
        fi
    done
fi
[[ -n "$SRC" ]] || { echo "DroidCam camera not found (set SRC=/dev/videoN)" >&2; exit 1; }
for d in "$AGENT_DEV" "$POLICY_DEV"; do
    [[ -e "$d" ]] || { echo "$d is missing: create it first (see top of $0)" >&2; exit 1; }
done

echo "Copying $SRC -> $AGENT_DEV (agent) + $POLICY_DEV (policy). Ctrl+C to stop."
exec ffmpeg -hide_banner -loglevel warning \
    -f v4l2 -input_format yuyv422 -video_size "$SIZE" -i "$SRC" \
    -map 0 -c:v rawvideo -pix_fmt yuyv422 -f v4l2 "$AGENT_DEV" \
    -map 0 -c:v rawvideo -pix_fmt yuyv422 -f v4l2 "$POLICY_DEV"
