# Auto Video

Makes faceless Hindi explainer videos automatically: AI voice, AI cartoon pictures, slow-zoom editing, soft music, captions, thumbnail.

## Get a video
1. Open the **Actions** tab → wait for the green tick (about 1.5 hours).
2. Open **Releases** → download `video.mp4`, `thumbnail.jpg`, `captions.srt`.
3. Upload to YouTube. Title, description and tags are in `youtube.txt`.

## Make a new video
Add `projects/<name>/scenes.json` (same format as `projects/safed-sagar`). Pushing it starts the build by itself.
You can also run it by hand: **Actions → Make video → Run workflow**.

## One-time setup
- **Voice:** create a free key at aistudio.google.com/apikey and save it as the repo secret `GEMINI_API_KEY` (Settings → Secrets and variables → Actions).

## Quick preview
**Actions → Make video → Run workflow**, set *preview* to e.g. `12` to make only the first 12 scenes (~5 min).

## Optional
- **Pictures:** made free on the GitHub computer with SD-Turbo. Optional: a `POLLINATIONS_TOKEN` repo secret switches to Pollinations (FLUX) pictures instead.
- **Your own music:** put `music.mp3` (copyright-free) in `assets/` or in the project folder.

Tools: Google Gemini TTS (voice; edge-tts if no key), Depth Anything V2 (3D camera), [Pollinations](https://pollinations.ai) (pictures), FFmpeg (editing).
