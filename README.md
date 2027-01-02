# amazing-ai

A GitHub Actions bot that posts one AI-generated "amazing fact" YouTube Short every day.

**Pipeline** (`python -m bot.main`)

1. **Script + fact-check** – a free LLM (Groq `gpt-oss-120b` by default, or Gemini) writes a 5-8 scene script as JSON. A second call (temperature 0, skeptical prompt; Google Search grounding is used with Gemini) checks every claim; failures are fed back and the script is regenerated (up to 8 attempts). Past topics from `data/history.json` are passed in and also checked in code, so facts don't repeat.
2. **Images** – one image per scene. Uses free Cloudflare Workers AI (natively vertical FLUX.2 klein first, FLUX.1 as backup) when `CLOUDFLARE_ACCOUNT_ID` + `CLOUDFLARE_API_TOKEN` are set, otherwise Pollinations (keyless mode is limited to ~1 image per 45 s per IP and adds a small logo, so a run takes a few extra minutes). Square images (FLUX.1 backup) are placed over a blurred vertical background; the final video is always 1080x1920 (9:16). A plain gradient is used if a single image fails; the run aborts if more than 2 fail.
3. **Voice** – `edge-tts` narration with word-level timestamps. If it runs past 55 s it is re-synthesised faster.
4. **Video** – ffmpeg: Ken Burns zoom per scene, scenes timed to the narration, word-by-word highlighted captions burned in. 1080x1920, under 60 s.
5. **Upload** – YouTube Data API v3 (`#Shorts`, AI-generated disclosure).
6. **History** – the workflow commits the updated `data/history.json` back to the repo.

## One-time setup

### 1. Free LLM key (pick one)
- **Groq (default, recommended):** create a key at <https://console.groq.com/keys> (email signup, no credit card) and add it as the repo secret `GROQ_API_KEY`. Free-tier limits are per model and change over time; each Short uses about 3 requests.
- **Gemini:** a key from <https://aistudio.google.com/apikey> as `GEMINI_API_KEY`. Google sometimes refuses the free tier for a given project or region (HTTP 403 "free tier is not available for this project").

If both keys exist Groq is used; force one with the repo variable `LLM_PROVIDER` (`groq` or `gemini`). Free-tier prompts may be used by the provider to improve its products; the bot only sends public trivia topics, never personal data.

### 2. YouTube OAuth credentials
1. In [Google Cloud Console](https://console.cloud.google.com), create a project and enable **YouTube Data API v3**.
2. Configure the OAuth consent screen, then create an **OAuth client ID** of type **Desktop app** and download the JSON.
3. **Publish the consent screen** (set status to *In production*). While it is in *Testing*, refresh tokens expire after 7 days and the bot will start failing.
4. Locally run:
   ```bash
   pip install google-auth-oauthlib
   python scripts/get_youtube_token.py path/to/client_secret.json
   ```
   Sign in with the Google account that owns the channel. Add the printed values as repo secrets: `YT_CLIENT_ID`, `YT_CLIENT_SECRET`, `YT_REFRESH_TOKEN`.

> **Heads-up:** YouTube has restricted `videos.insert` uploads from API projects that haven't passed its compliance audit: they are locked to *private*. If your uploads stay private even with `public` selected, apply for the audit via YouTube's API Services form. Check the current YouTube API docs for the latest policy.

### 3. Repo settings
- **Settings → Actions → General → Workflow permissions**: allow *Read and write permissions* (needed to commit the history file).
- Optional repo variables (**Settings → Secrets and variables → Actions → Variables**): `YT_PRIVACY` (default `public`), `LLM_PROVIDER`, `GROQ_MODEL` / `GEMINI_MODEL` (comma-separated lists, tried in order), `FACTCHECK_GROUNDING` (`true`/`false`, Gemini only), `TTS_VOICE`, `MUSIC` (`false` disables background music), `MUSIC_GAIN_DB`, `MUSIC_MARGIN_DB`.

**Background music:** every Short gets a soft ambient track generated on the fly (mood follows the topic category; no downloads, so no licensing or Content ID issues). It ducks under the narration and the bot measures the result and logs `Music sits X dB below the voice`, re-mixing if it is too loud or too quiet.
- **Images (recommended, free):** create a free Cloudflare account (no card), copy your **Account ID** (dashboard sidebar or the Workers & Pages overview), and create an **API token** with the *Workers AI* permission (My Profile → API Tokens → Create Token → use the "Workers AI" template). Add them as secrets `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN`. Cloudflare's free plan includes a daily Workers AI allowance (FLUX images cost a small fraction of it).
- Optional secret `POLLINATIONS_TOKEN` (key from enter.pollinations.ai): removes the keyless rate limit and logo, but the free credit is small.

## Running it

**Always start with a dry run:** *Actions → Daily Short → Run workflow*. `dry_run` defaults to **true**: it builds the video and attaches `short.mp4` and `script.json` as a downloadable artifact without uploading anything. When you're happy, run it again with `dry_run` off and `privacy: private`, check the upload in YouTube Studio, then let the schedule take over.

The schedule posts **3 Shorts a day** at 03:30, 08:30 and 13:30 UTC (09:00, 14:00, 19:00 IST); change the cron lines in `.github/workflows/daily-short.yml` and the repo variable `DAILY_POSTS` (default 3) together. Each scheduled run stops once `DAILY_POSTS` Shorts exist for the current UTC day, and each uses a different topic category. Quota check: 3 uploads x 1,600 units = 4,800 of the default 10,000 daily YouTube API units.

Local run:
```bash
pip install -r requirements.txt   # also needs ffmpeg and a bold sans font (DejaVu Sans)
cp .env.example .env              # fill in, then: export $(grep -v '^#' .env | xargs)
python -m bot.main --dry-run
```

## Layout

```
bot/                 pipeline modules (scriptgen, images, voice, align, captions, video, youtube, history, main)
data/history.json    posted topics/facts (committed by the workflow)
scripts/get_youtube_token.py   one-time OAuth helper
tests/               offline unit tests (pytest)
.github/workflows/   daily-short.yml (the bot), ci.yml (tests)
```

## Notes

- The fact-check is a second model pass (Google Search grounding is only available with Gemini; with Groq it relies on the model's own knowledge). It catches many errors but not all; spot-check early uploads.
- Everything here is free: Groq or Gemini free tier, Pollinations, edge-tts, ffmpeg, the YouTube Data API quota (an upload costs 1,600 of the default 10,000 daily units) and GitHub Actions on a public repo. Free tiers change, so if a step starts failing with HTTP 429/403, check that provider's current limits.
- GitHub disables scheduled workflows in repos with no activity for 60 days; the daily history commit keeps this one active.
- Failed runs leave the video and script in the run's artifacts for 7 days.
