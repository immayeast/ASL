# ASL Bridge

A video call with an agent that understands American Sign Language. Sign, then lower your hands: the agent reads
your signs and fingerspelling, and answers in large captions, out loud, or by signing back with an animated figure.
When it is unsure, it answers its best guess and you can tap any word of your caption to fix it.

Only the supported vocabulary (about 360 everyday signs) is recognized, and this is not a substitute for a qualified
interpreter.

## How it works

- The browser sends camera frames to the server, which tracks hands, body and face with MediaPipe and reads them
  with our sign model (trained on ASL Citizen) and fingerspelling reader (trained on Google's fingerspelling data).
- The conversation agent gets only the recognized sign names, typed text and the current call; never video or images.
  It uses the workshop's language model.
- Frames are processed in memory and never stored. On this hosted demo nothing anyone signs is kept, calls don't
  remember each other, and training is off.

## Run

    uv sync
    uv run --locked --env-file .env python main.py   # http://localhost:8080 (or $PORT)

For a local run, copy `.env.example` to `.env` and paste a development token from Account → Local development token. MediaPipe's hand tracker
(Apache-2.0, Google) is included; its body and face trackers are downloaded on first start. Use Chrome or Safari and allow the camera.
