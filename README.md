# PostureGuard — Real-Time Webcam Posture Checker

A privacy-first web application that monitors your sitting posture in real time through your web camera using **TensorFlow.js MoveNet** running 100% locally in your browser.

## Features
- **Multi-Person Posture Detection (Up to 6 People)**: Powered by **MoveNet MultiPose Lightning** (with automatic fallback to MediaPipe multi-pose), plus a **Single (HD)** toggle using **MoveNet SinglePose Thunder**.
- **Real-Time Age Range & Gender Detection**: Runs an isolated on-device `@vladmandic/face-api` (`tinyFaceDetector` + `ageGenderNet`) engine to display each person's estimated age range (e.g., `24–30 yrs`) and gender (`Male` / `Female` with confidence) on live video, uploaded photos, and captured snapshots.
- **Per-Person Tracking & Roster**: Displays individual skeletons, floating `P1 · Score` badges above each person's head, and a clickable **Detected People** roster to inspect any person's detailed metrics.
- **100% On-Device AI**: Video frames are processed locally via WebGL/WASM; nothing is ever uploaded.
- **Front View & Side View Modes**:
  - **Front View** (standard desk/laptop webcam): Tracks neck/slouch drop, shoulder levelness, head tilt, and forward screen lean.
  - **Side View** (profile check): Tracks forward head angle (ear-to-shoulder vertical stack), torso inclination, and head pitch.
- **Personal Calibration**: 3-second upright baseline capture adapts measurements to your body proportions and camera angle.
- **Gentle Audio Alerts**: Synthesized Web Audio chime after sustained slouching (configurable grace period and sensitivity).
- **Session Analytics**: Live posture score gauge, session time, % good posture, streak timer, slouch count, and real-time score sparkline.
- **Interactive Demo Mode**: Preview the full interface, skeleton overlay, and posture metrics without turning on a camera.

## Running Locally

Because browsers require `localhost` or HTTPS for webcam access (`getUserMedia`) and ES modules, serve the folder with a local web server:

```bash
python3 -m http.server 8080
```

Then open **http://localhost:8080** in Chrome, Edge, Safari, or Firefox and click **Start Camera**.

## Deploying to Vercel

This project includes a [vercel.json](vercel.json) with `Permissions-Policy: camera=(self)` and `X-Frame-Options: SAMEORIGIN` headers so webcam streaming and the on-device age/gender engine work cleanly over HTTPS.

1. Push the repository to GitHub (or GitLab/Bitbucket).
2. Import the repository in [Vercel](https://vercel.com/new) (Framework Preset: **Other**, Build Command: *(leave empty)*, Output Directory: `.`), or deploy via `npx vercel --prod`.
