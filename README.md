# PRAVIN FX — AI Beat Editor

A local-first automatic beat-sync editor with a browser UI, FFmpeg rendering backend, and Electron desktop shell.

## What works
- Upload multiple video clips plus one music track.
- Detect beats/BPM with librosa (with a lightweight energy-flux fallback).
- Create cuts at every 1, 2, or 4 detected beats.
- Apply selective 0.65× slow motion on selected accent sections.
- Render a final MP4 with the uploaded music track and selected 9:16, 16:9, or 1:1 framing.
- Download the finished MP4 from the browser.

## Requirements
- Python 3.10+ (3.11/3.12 recommended for easiest dependency compatibility)
- FFmpeg and FFprobe installed and available on PATH
- Node.js 18+ only if using the Electron desktop shell

## Start on Windows
1. Install FFmpeg and add its `bin` directory to PATH.
2. Double-click `start_backend.bat`; first launch installs Python packages.
3. Open `index.html` in Chrome/Edge.
4. Upload clips and a music track, then click **Generate my beat edit**.

## Start on macOS/Linux
1. Install FFmpeg (`brew install ffmpeg` or your distro package manager).
2. Run `./start_backend.sh`.
3. Open `index.html` in a browser.

## Desktop shell
1. Start the backend as above.
2. In a terminal: `cd desktop && npm install && npm start`.

The Electron shell loads the same local editor UI. The Python backend must be running separately. For a distributable installer, package the Python backend and FFmpeg with an installer/build pipeline appropriate to the target OS.

## Important limitations
- This is a working first version, not a professional NLE. Clip selection is round-robin and slow-motion accents are rule-based, not semantic AI scene selection.
- Uploads are processed locally by the backend. Do not expose this development server publicly without authentication, upload limits, isolation, and storage cleanup.
- The 4K option renders UHD dimensions (2160×3840 for 9:16, 3840×2160 for 16:9, 2160×2160 for 1:1) and will be substantially slower and larger than 1080p.
- Very short clips may be repeated; source audio from video clips is intentionally discarded in favor of the uploaded music.
