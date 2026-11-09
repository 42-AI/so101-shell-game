#!/usr/bin/env bash
# Show the two iPhone copies live (low latency). Close the windows or Ctrl+C to stop.
# Note: while open, the viewers hold the devices, so the agent/policy can't read them.
FFPLAY=${FFPLAY:-ffplay}
for spec in "agent:/dev/video20" "policy:/dev/video21"; do
    "$FFPLAY" -hide_banner -loglevel error -fflags nobuffer -flags low_delay -framedrop \
        -window_title "${spec%%:*} ${spec#*:}" \
        -f v4l2 -input_format yuyv422 -video_size 640x480 -i "${spec#*:}" &
done
wait
