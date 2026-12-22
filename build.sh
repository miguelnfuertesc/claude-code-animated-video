#!/bin/bash
# Builds the film. Needs: gcc, ffmpeg, python3 with numpy scipy opencv-python kokoro-onnx
set -e; cd "$(dirname "$0")"; [ -e models ] || mkdir models
U=https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0
for f in kokoro-v1.0.onnx voices-v1.0.bin; do [ -f models/$f ] || curl -L -o models/$f $U/$f; done
gcc -O3 -march=native -ffast-math -w render.c -o r -lm
python3 voices.py; python3 anim.py; python3 bg.py; python3 mix.py
A=${1:-0}; B=${2:-492}   # optional: first and last frame, for a quick test
./r anim.bin bg $A $B 8 | ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s 1080x1920 -framerate 30 -i - -i mix.wav -vf "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p" -c:v libx264 -crf 20 -preset medium -colorspace bt709 -color_primaries bt709 -color_trc bt709 -af loudnorm=I=-15:TP=-1.5 -c:a aac -b:a 192k -shortest -movflags +faststart video.mp4
echo "Done: video.mp4"
