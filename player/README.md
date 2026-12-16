# Mapgen player

[Open the player](https://playmapgen.pages.dev) · [Get the model on Hugging Face](https://huggingface.co/xdLawless/mapgen) · [Run the generator locally](https://github.com/adonis-singh/mapgen-4k#generate-charts-locally)

Select a song and a difficulty. Press **Enter** to start, **A S K L** to play and **Escape** to pause. **Map Preview** plays the chart automatically. Use **F3** and **F4** to adjust scroll speed.

## Make a map

On the hosted player, choose **Make map** and upload an audio file or paste a YouTube or YouTube Music link. Leave **Auto** selected to follow the song, choose **Easy** or **Hard** for a lighter or busier chart, or enter targets such as `9, 12.5, 15` under **Custom**. Under **Output**, choose whether to add the pack to your library or download it directly. The server runs the model.

The hosted player accepts songs from 10 seconds to 5 minutes, files up to 12 MiB and up to three difficulties per song. You can submit three songs per hour from one IP address. Use recordings and links you have permission to process. Check [YouTube’s terms](https://www.youtube.com/static?template=terms) before submitting links.

The browser stores your library, scores, skins and settings on this device. Clearing site data removes them. Download any packs you want to keep. Every exported pack includes its audio.

## Share a generated map

On the public player, select a generated map and a difficulty. Choose **Share → Create link → Copy link**. Anyone with the link can add the audio and all difficulties to their library. The player selects the difficulty you shared. Only share audio you have permission to distribute.

Links expire after seven days. Use **Share → Revoke link** on the original browser to stop new downloads. Revoking a link leaves previously saved copies intact. Clearing site data removes your ability to revoke links.

The Worker stores shared packs separately from the generation queue. It accepts Mapgen 4-key packs up to 12 MiB with up to three difficulties. Storage is capped at 768 MiB with ten upload attempts per IP per hour. Sharing and opening links do not use the GPU.

## Import and export

**Import maps** opens Quaver packs (`.qp`), osu!mania beatmap sets (`.osz`) and StepMania dance-single charts (`.sm` with audio in a ZIP). For loose files, select one song’s chart, audio and optional background together.

Use **Export** to convert formats. StepMania needs four lanes and one shared timing grid. It rounds notes to 48 rows per beat. Keep the original file if you need game-specific effects, storyboards, custom sounds or scroll changes. The player skips unsupported modes and rejects scratch keys, independent timing groups and StepMania warps.

## Customize play

| In Options | What you can change |
| --- | --- |
| Note colors | Choose a palette or set tap and hold colors by lane. |
| Judgments | Drag feedback on the preview. Rename, recolor or hide individual judgments. |
| HUD | Choose **Right of lanes → Combo + judgments** to match the video. Adjust each height separately. |
| Hit sounds | Choose tap and release sounds, adjust pitch and volume, or import a clip up to five seconds long. |
| Audio & timing | Run **Optimise** on the output device you play with. Use **Tap calibration** for your input offset. |

Optimise measures browser frame timing and the audio clock. It can turn off hit sounds that would arrive late. Physical keyboard and display delays require separate calibration. Recheck after switching headphones or displays.

## Build and test

From this directory, use Node 24 or newer. Set `CHROME` to a Chrome or Chromium executable for the browser tests.

```sh
npm ci
npm run check
npm test
npm run test:demo
npm run serve
```

Open [the local player](http://127.0.0.1:4189/). The static build includes six songs with three charts each. It plays and converts maps locally. New charts from audio require a GPU server.

| Command | Directory | Contents |
| --- | --- | --- |
| `npm run build` | `dist-demo/` | Static player and six songs |
| `npm run build:release` | `dist-release/` | Empty library and file upload form |
| `npm run build:public` | `dist-public/` | Six songs and the Cloudflare generation client |
| `npm run build:private` | `dist/` | Additional local packs and a private generation client |

The private build requires `../out/current/metrics/recordings.json` and the packs in `../out/current/Quaver/`. Each entry supplies `title`, `pack`, `creator`, `theme` (0–5) and the original audio’s `sha256`. Use `replaces` for superseded pack hashes. Reserve `sameNotesAs` for an earlier pack with identical notes and difficulty order so scores stay attached.

With a running server, set `URL` to its address including the trailing slash and `SHOTS` to a screenshot directory. To test generation, run `node test/generation.mjs /path/to/track.flac '9, 12.5, 15'`. The test uploads the song, reloads the page, downloads the result and plays it.

## Host a private generator

The private server uses [Tailscale Serve](https://tailscale.com/kb/1312/serve#identity-headers) to identify users. It trusts the login header on loopback. Restrict host and tailnet access to trusted users. Keep this server off the public internet. Tagged clients without a user identity cannot submit jobs.

On a Linux GPU host, install [uv](https://docs.astral.sh/uv/), FFmpeg and ffprobe with the `fd` protocol, `flock` and a C++17 compiler. From the player directory, build the client and install the generator. Use your own audio for the first run. Download the speech model under the service account before starting the worker offline.

```bash
npm run build:release
service="$HOME/.local/share/mapgen-service"
model="$HOME/models/mapgen"
site="$HOME/.local/share/mapgen-player"
mkdir -p "$service" "$model" "$HOME/.config/systemd/user" "$site"
uvx --from huggingface_hub hf download xdLawless/mapgen mapgen.pt --local-dir "$model"
uv venv --python 3.12 "$service/venv"
uv pip install --python "$service/venv/bin/python" --torch-backend cu128 \
  'torch==2.11.0' 'torchaudio==2.11.0' .. -r server/requirements.txt
"$service/venv/bin/python" -m unittest discover -s server
"$service/venv/bin/python" -c 'from torchaudio.pipelines import WAV2VEC2_ASR_BASE_960H as model; model.get_model()'
"$service/venv/bin/mapgen" /path/to/song.mp3 --format qp --out-dir "$service/check"
cp server/service.py "$service/"
cp server/mapgen-player.service "$HOME/.config/systemd/user/"
cp -r dist-release/. "$site/"
systemctl --user daemon-reload
systemctl --user enable --now mapgen-player
sudo tailscale serve --bg --https=8444 "$site"
sudo tailscale serve --bg --https=8444 --set-path=/api http://127.0.0.1:4190
```

The server runs one GPU job at a time. Each user can have two active requests and start twelve uploads per hour. The queue holds eight active requests and up to 32 jobs including unclaimed results. Files can be up to 512 MiB and songs up to 12 minutes. Uploads time out after five minutes and processing after 30 minutes. The browser requests deletion after import. Unclaimed results expire after 24 hours. Restarting the service clears its in-memory queue.

Check failures with `journalctl --user -u mapgen-player`. To enable video links on the private build, add `--youtube` to the service command and install yt-dlp with a supported JavaScript runtime.

## Host the Cloudflare client

Build `dist-public/` and deploy it with [the Worker configuration](wrangler.jsonc). The Worker queues jobs in one SQLite Durable Object. A separate [GPU process](server/pull.py) polls the queue over HTTPS. Keep the checkpoint on the GPU host and Cloudflare deployment credentials on the deployment machine.

The [example systemd unit](server/mapgen-public.service) assumes Arch Linux, bubblewrap, the Python environment above and both `pull.py` and `service.py` in `~/.local/share/mapgen-public/`. Install yt-dlp and its JavaScript components in the service environment. Set these values in `~/.config/mapgen/queue.env` and restrict that file to the service user.

| Variable | Value |
| --- | --- |
| `QUEUE_ORIGIN` | HTTPS origin of the Worker, without a trailing slash |
| `GPU_KEY` | A random secret of at least 40 characters, also stored as a Worker secret |
| `NODE_BINARY` | Absolute path to the Node executable |

The queue permits six active requests, one per IP address and 120 submissions in 24 hours. The Worker uses a keyed IP digest for quotas. For links, only the video ID enters the queue. The downloader runs without account cookies. The Worker removes the input when the GPU host claims a job. The host deletes temporary files after processing. Results expire after import or 15 minutes. Cloudflare’s backup retention applies separately.

Stop the outbound service to pause generation. New submissions close after 30 seconds without a heartbeat. If both services share one GPU, they must use the same lock.

### Serve the player at a Pages address

The hosted player uses a Cloudflare Pages project for the public address. Its [service binding](pages/wrangler.jsonc) forwards only the job and map sharing routes to the generation Worker. Keep the GPU worker on its original queue origin.

After deploying the Worker, set your project name and Worker service name in `pages/wrangler.jsonc`. From the player directory, run the commands below with an authenticated Wrangler CLI.

```sh
npm run build:public
cd pages
mkdir -p public
cp -R ../dist-public/. public/
cp _worker.js _routes.json public/
wrangler pages deploy public --branch main
```

Browser storage belongs to each origin. Export maps from an old address before moving them to a new one.

## Credits

The player adapts [Quaver](https://github.com/Quaver/Quaver/tree/52319636830d1453b6b332047eeb81bb2915e7d7) under [MPL 2.0](LICENSE). See [NOTICE](NOTICE) for attribution. Mapgen supplies the browser rendering, audio, input, storage, artwork and synthesized sounds. **About Mapgen** links to the player source and license notices.

Each track has [separate terms](demo/demo.txt). Keep the credits with the files. Include `source.zip`, `source/LICENSE`, `licenses.txt` and any bundled music credits when distributing a player build.
