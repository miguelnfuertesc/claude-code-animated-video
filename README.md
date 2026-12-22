# Lion and robot, made with code

- `render.c`: the 3D renderer. Models the lion and robot with math formulas, grows the hair, lights and films it.
- `anim.py`: acting, lip sync (read from the voices), blinks and cameras.
- `bg.py`: the blurred sunset savanna.
- `voices.py`: dialogue with kokoro-onnx, plus the lion and robot voice effects. Change the lines in `LINES`.
- `mix.py`: wind, crickets, servos, growl and music, all synthesized.
- `build.sh`: runs everything. `./build.sh 0 10` renders only 10 frames as a test.

Built and tested on Linux. On Windows, use WSL.
The full render takes roughly 45 minutes on one processor core.
If you change the dialogue, adjust `START` and `CUT` in `anim.py`.
