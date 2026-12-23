# Lev Shomea Event Video Agent

An AI agent that turns raw event footage into a finished, branded highlight video. It was built for the
"Lev Shomea" organization: the user drops an event's videos and photos into a folder, picks a few options
in a Hebrew web form, and gets a promo or summary video with titles, quotes, subtitles, music and logos.

## Demo


https://github.com/user-attachments/assets/b73ce8e7-3774-42c1-a853-8451f0af5095


A real event video made by the agent (raw footage in, finished video out).
**[▶ Watch the video](https://github.com/dassi-git/lev-shomea-video-agent/raw/main/docs/demo.mp4)** (60 seconds), or click the frames:

[![Frames from a video made by the agent](docs/frames.jpg)](https://github.com/dassi-git/lev-shomea-video-agent/raw/main/docs/demo.mp4)

## What it does

- **Watches the footage.** Local signal analysis (motion, sharpness, audio) plus Claude vision to rate every
  moment of every clip, so the API sees only the frames worth looking at.
- **Picks the content.** Transcribes the speakers (ElevenLabs Scribe), identifies who is speaking, and has
  Claude choose complete, meaningful quotes, never cutting mid-sentence and never placing one speaker's
  audio under another person's picture.
- **Edits like a person.** Crowd shots and photos over the speech, virtual camera moves computed
  frame by frame, cuts on the music beat, animated opening and closing titles, on-screen story lines.
- **Music.** Three modes: the user's own file, a choice from a shared library (with the CC BY credit
  added to the ending screen automatically), or original music generated to the exact length.
- **Subtitles.** Hebrew, English or Yiddish subtitles, with a review screen before rendering.
- **Must-include material.** The user can mark specific photos or video ranges that must appear.
- **Cheap revisions.** After a video is made, the user describes changes in plain Hebrew ("move the photo
  to the end", "put this logo on the right"). One small Claude call turns the request into editing
  operations; a content-hashed shot cache re-renders only what changed.
- **Learns standing rules.** The user can teach rules ("prefer short quotes") that apply to every
  future video.
- **Cost estimate and meter.** An estimate before each run and the actual cost after it.

## Requirements

- Windows, Python 3.12+
- [FFmpeg](https://ffmpeg.org/) (`winget install Gyan.FFmpeg`)
- An Anthropic API key and an ElevenLabs API key

## Setup

```bat
cd agent
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
```

Put your keys in `agent\.env`, put logos in `brand\logos\source`, and songs in `music_library`
(the songs listed in `music_library\library.json` are by Kevin MacLeod, incompetech.com, CC BY 4.0).

## Run

Double-click `הפעלת הסוכן.bat`. A Hebrew form opens in the browser (local only, 127.0.0.1).
Each event goes in its own folder under `events\`.

## Tech

Python, Claude API (Opus, vision, streaming), ElevenLabs (speech-to-text, music), FFmpeg, Pillow, NumPy.

## Credits

Music in the demo video: "Heartwarming" by Kevin MacLeod (incompetech.com),
licensed under [Creative Commons: By Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).

The event footage, the logos and the names shown belong to the Lev Shomea organization and are used
with its permission.
