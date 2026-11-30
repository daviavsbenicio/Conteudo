# Rocket Baby — looping nursery-rhyme YouTube Short

`rocket_baby_short.mp4` — 16 s, 1080×1920 (9:16), 30 fps, H.264 + AAC, loudness ≈ -14 LUFS, seamless loop.

Everything is generated in code from one character image (`assets/baby.png`): no video-AI service.

**Song (original):**
> Three! Two! One! Blast off! / Zoom zoom zoom, to the moon! / Up, up, up, rocket baby! /
> Twinkle stars, hello Mars! / Boop the moon! Boop! Boop! Boop! / Spin around and loop-de-loop! /
> Bumpy, bumpy, coming down! / BOING! Back home on the ground! → (loops back to "Three!")

## Rebuild

```bash
pip install opencv-python-headless scipy rembg kokoro-onnx soundfile pillow numpy
# models (not committed)
mkdir -p ~/.u2net models
curl -L -o ~/.u2net/isnet-general-use.onnx https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx
curl -L -o assets/kokoro.onnx https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx
curl -L -o assets/voices.bin  https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin

python segment.py .                          # assets/mask_raw.png (already committed)
python audio.py assets build                 # build/mix.wav + build/mouth.json
python render.py assets build rocket_baby_short.mp4
python render.py assets build x.mp4 0,8.05   # optional: preview single frames as PNGs in build/
```

- `timeline.py` — tempo, lyrics, melody, chords (single source of truth for audio + visuals)
- `audio.py` — TTS vocals pitched onto the melody, drums/bass/ukulele/glockenspiel, cartoon SFX
- `render.py` — character rig (cut-out, blinks, lip-flap from the vocal track, head bob, squash & stretch),
  rocket, sky→space journey, planets with faces, particles, karaoke captions, camera moves
