# Auto Video

Makes faceless Hindi explainer videos automatically: AI voice, AI cartoon pictures, slow-zoom editing, soft music, captions, thumbnail.

## Get a video
1. Open the **Actions** tab → wait for the green tick (about 1.5 hours).
2. Open **Releases** → download `video.mp4`, `thumbnail.jpg`, `captions.srt`.
3. Upload to YouTube. Title, description and tags are in `youtube.txt`.

## Make a new video
Add `projects/<name>/scenes.json` (same format as `projects/safed-sagar`). Pushing it starts the build by itself.
You can also run it by hand: **Actions → Make video → Run workflow**.

## Optional
- **Pictures:** made free on the GitHub computer with SD-Turbo. Optional: a `POLLINATIONS_TOKEN` repo secret switches to Pollinations (FLUX) pictures instead.
- **Your own music:** put `music.mp3` (copyright-free) in `assets/` or in the project folder.

Tools: [edge-tts](https://github.com/rany2/edge-tts) (voice), [Pollinations](https://pollinations.ai) (pictures), FFmpeg (editing).
