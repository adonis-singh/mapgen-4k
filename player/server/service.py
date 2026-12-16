"""Private, same-origin generation queue for the Mapgen player."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass, field
import json
import logging
import math
import os
from pathlib import Path
import re
import secrets
import signal
import sys
import tempfile
from collections import Counter, deque
from urllib.parse import parse_qs, urlsplit

from aiohttp import web

MAX_BYTES = 512 * 1024 * 1024
MAX_SECONDS = 720
TTL_SECONDS = 24 * 3600
MAX_ACTIVE = 8
MAX_PER_USER = 2
MAX_HOURLY = 12
MAX_STORED = 32


class SongError(Exception):
    """An input or generation error that can be shown to the player."""


def difficulties(value: str) -> str | list[float]:
    if value in ("auto", "easy", "hard"):
        return value
    parts = re.split(r"\s*,\s*|\s+", value.strip())
    if any(not re.fullmatch(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", part) for part in parts):
        raise web.HTTPBadRequest(text="Enter numbers separated by commas or spaces.")
    levels = [float(part) for part in parts]
    if any(not math.isfinite(q) or q <= 0 for q in levels):
        raise web.HTTPBadRequest(text="Difficulties must be positive numbers.")
    # The generator uses :g in each chart filename.
    if len({f"{q:g}" for q in levels}) != len(levels):
        raise web.HTTPBadRequest(text="Enter distinct difficulties.")
    return levels


def youtube_id(link: str) -> str:
    """Resolve the video ID locally. Only a canonical single-video URL reaches yt-dlp."""
    raw = link.strip()
    if "://" not in raw:
        raw = "https://" + raw
    try:
        url = urlsplit(raw)
        host = url.hostname
    except ValueError:
        raise SongError("Enter a valid YouTube video link.") from None
    if url.scheme not in ("https", "http") or url.username is not None:
        raise SongError("Enter a YouTube video link.")
    path = url.path.strip("/")
    key = ""
    if host in {"youtu.be", "www.youtu.be"}:
        key = path
    if host in {"www.youtube.com", "youtube.com", "m.youtube.com", "music.youtube.com"}:
        if path == "watch":
            key = parse_qs(url.query).get("v", [""])[0]
        elif path.startswith(("shorts/", "live/", "embed/")):
            key = path.split("/", 1)[1]
    if not re.fullmatch(r"[a-zA-Z0-9_-]{11}", key):
        raise SongError("Paste a link to one YouTube or YouTube Music video.")
    return key


def clean(text: str) -> str:
    # The title also becomes a filename inside a native .qp archive.
    return " ".join(text.split()).encode()[:160].decode(errors="ignore")


@dataclass
class Job:
    root: Path
    title: str
    levels: str | list[float]
    video: str = ""
    owner: str = ""
    artist: str = ""
    state: str = "queued"
    stage: str = "Queued"
    charts: list[dict] = field(default_factory=list)
    task: asyncio.Task | None = None
    expiry: asyncio.TimerHandle | None = None
    hosted: bool = False

    @property
    def source(self):
        return self.root / "source"

    async def command(self, *args, error, media=False, model=None):
        """Keep the request loop responsive and terminate the process group on cancel."""
        if self.hosted and args[0] in ("ffmpeg", "ffprobe", "yt-dlp"):
            sandbox = ("bwrap", "--unshare-all", "--die-with-parent", "--clearenv",
                       "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib",
                       "--symlink", "usr/lib", "/lib64", "--proc", "/proc", "--dev", "/dev",
                       "--tmpfs", "/tmp", "--bind", str(self.root), "/job", "--chdir", "/job")
            if args[0] == "yt-dlp":
                # Only the downloader needs networking. No home directory,
                # account cookies, host configs, GPU or queue credentials.
                args = (*sandbox, "--share-net", "--ro-bind", "/etc/resolv.conf", "/etc/resolv.conf",
                        "--ro-bind", "/etc/ssl/cert.pem", "/etc/ssl/cert.pem",
                        "--ro-bind", sys.base_prefix, "/runtime", "--ro-bind", sys.prefix, "/venv",
                        "--ro-bind", os.environ["NODE_BINARY"], "/bin/node",
                        "--setenv", "HOME", "/tmp", "--setenv", "PATH", "/bin:/usr/bin",
                        "--setenv", "PYTHONPATH", "/venv/lib/python%d.%d/site-packages" % sys.version_info[:2],
                        "/runtime/bin/python3", "-m", "yt_dlp", *args[1:])
            else:
                args = (*sandbox, "/usr/bin/" + args[0], *args[1:])
        source = self.source.open("rb") if media else None
        try:
            proc = await asyncio.create_subprocess_exec(
                *args,
                cwd=self.root,
                start_new_session=True,
                stdin=asyncio.subprocess.PIPE if model else source or asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        finally:
            if source:
                source.close()
        try:
            if model:
                proc.stdin.write(json.dumps(model).encode())
                await proc.stdin.drain()
                proc.stdin.close()
                log = asyncio.create_task(proc.stderr.read())
                async for line in proc.stdout:
                    if not line.startswith(b"{"):
                        continue
                    message = json.loads(line)
                    if "stage" in message:
                        self.stage = message["stage"]
                    if "charts" in message:
                        self.charts = message["charts"]
                stderr = await log
                await proc.wait()
                result = b""
            else:
                result, stderr = await proc.communicate()
        finally:
            if proc.returncode is None:
                os.killpg(proc.pid, signal.SIGKILL)
                await proc.wait()
        if proc.returncode:
            logging.warning(
                "%s failed (%d) %s",
                Path(args[0]).name,
                proc.returncode,
                "" if self.hosted else stderr.decode(errors="replace")[-1400:],
            )
            raise SongError(error)
        return result

    async def download(self):
        self.stage = "Downloading YouTube audio"
        seconds = 300 if self.hosted else MAX_SECONDS
        limit = 12 * 1024**2 if self.hosted else MAX_BYTES
        raw = await self.command(
            "yt-dlp",
            "--ignore-config",
            "--no-plugin-dirs",
            "--no-remote-components",
            "--no-cookies",
            "--use-extractors",
            "youtube",
            "--no-playlist",
            "--no-progress",
            "--no-simulate",
            "--write-thumbnail",
            "--fixup",
            "never",
            "--output",
            "thumbnail:thumb.%(ext)s",
            "--force-ipv4",
            "--js-runtimes",
            "node",
            "--no-cache-dir",
            "--match-filters",
            f"!is_live & duration <= {seconds}" + (" & duration >= 10" if self.hosted else ""),
            "--max-filesize",
            str(limit),
            "--format",
            "bestaudio[protocol=https]",
            "--socket-timeout",
            "20",
            "--retries",
            "2",
            "--extractor-retries",
            "2",
            "--output",
            "source",
            "--print",
            "after_move:%(.{title,artist,track,uploader})j",
            "https://www.youtube.com/watch?v=" + self.video,
            error="Couldn’t download the audio. Use a public video or upload the song file.",
        )
        if not raw.strip() or not self.source.is_file() or self.source.stat().st_size > limit:
            raise SongError(f"Choose a public video up to {seconds // 60} minutes long with an audio track.")
        thumb = next(self.root.glob("thumb.*"), None)
        if thumb:
            await self.command(
                "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file",
                "-i", thumb.name, "-frames:v", "1", "-q:v", "3", "cover.jpg",
                error="Couldn’t read this YouTube thumbnail.",
            )
        data = json.loads(raw)
        self.title = clean(data.get("track") or data["title"])
        self.artist = clean(data.get("artist") or data.get("uploader") or "YouTube")

    async def prepare(self):
        self.stage = "Preparing audio"
        # Seekable stdin supports M4A with metadata at the end of the file. The
        # demuxer can only access the supplied descriptor, including for playlists.
        source = ("-v", "error", "-protocol_whitelist", "fd", "-i", "fd:")
        failure = "Couldn’t read this audio. Choose a playable song or video with sound."
        meta = await self.command(
            "ffprobe",
            *source,
            "-show_entries",
            "format=duration,format_name:format_tags=title,artist:stream=codec_type,width,height",
            "-of",
            "json",
            error=failure,
            media=True,
        )
        details = json.loads(meta)
        info = details["format"]
        seconds = 300 if self.hosted else MAX_SECONDS
        too_long = f"Choose a song up to {seconds // 60} minutes long."
        if float(info.get("duration", 0)) > seconds + 0.1:
            raise SongError(too_long)
        visual = next((s for s in details["streams"] if s["codec_type"] == "video"), None)
        if visual and not self.video and 0 < visual.get("width", 0) * visual.get("height", 0) <= 25_000_000:
            await self.command(
                "ffmpeg", "-nostdin", *source, "-map", "0:v:0", "-map_metadata", "-1",
                "-frames:v", "1", "-vf", "scale=960:960:force_original_aspect_ratio=decrease",
                "-q:v", "3", "cover.jpg", media=True, error="Couldn’t read this cover image.",
            )
        tags = {k.lower(): v for k, v in info.get("tags", {}).items()}
        if tags.get("title"):
            self.title = clean(tags["title"])
        if tags.get("artist"):
            self.artist = clean(tags["artist"])
        if not self.hosted and info["format_name"] == "mp3" and float(info.get("duration", 0)) > 0:
            # Use the same audio bytes in the CLI, acoustic encoder and pack.
            self.source.replace(self.root / "audio.mp3")
            return
        await self.command(
            "ffmpeg",
            "-nostdin",
            *source,
            "-map",
            "0:a:0",
            "-map_metadata",
            "-1",
            "-vn",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "256k",
            "-t",
            str(seconds + 1),
            "audio.mp3",
            error=failure,
            media=True,
        )
        duration = float(
            await self.command(
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "csv=p=0",
                "audio.mp3",
                error=failure,
            )
        )
        if duration > seconds + 0.1:
            raise SongError(too_long)
        if self.hosted and (not math.isfinite(duration) or duration < 10):
            raise SongError("Choose a song at least 10 seconds long.")
        self.source.unlink()

    async def generate(self, config):
        self.state = "running"
        if self.video:
            await self.download()
        await self.prepare()
        self.stage = "Waiting for the GPU"
        await self.command(
            "flock",
            "--no-fork",
            str(Path(os.environ["XDG_RUNTIME_DIR"]) / "mapgen-gpu.lock"),
            config.python,
            "-u",
            "-m",
            "mapgen.web_v7",
            model=dict(
                title=self.title,
                artist=self.artist or "Unknown artist",
                levels=self.levels,
                checkpoint=config.checkpoint,
                weights=config.weights,
                gpu_fraction=config.gpu_fraction,
            ),
            error="Map generation failed. Try another track or difficulty.",
        )
        expected = 1 if isinstance(self.levels, str) else len(self.levels)
        if len(self.charts) != expected or not (self.root / "map.qp").is_file():
            raise SongError("Generation ended before all the requested charts were ready.")
        self.state = "ready"
        self.stage = "Map ready"


def create_app(config):
    app = web.Application(client_max_size=MAX_BYTES)
    jobs: dict[str, Job] = {}
    gpu = asyncio.Lock()
    uploading = Counter()
    history = deque()

    def owner(request):
        # Only Tailscale Serve on the trusted loopback host may proxy this API.
        login = request.headers.get("Tailscale-User-Login")
        if not login:
            raise web.HTTPForbidden(text="Map generation requires a signed-in Tailscale user.")
        return login

    def discard(key):
        job = jobs.pop(key)
        if job.expiry:
            job.expiry.cancel()
        for path in job.root.iterdir():
            path.unlink()
        job.root.rmdir()

    async def run(key):
        job = jobs[key]
        try:
            async with gpu:
                async with asyncio.timeout(30 * 60):
                    await job.generate(config)
        except SongError as exc:
            job.state, job.stage = "failed", str(exc)
        except TimeoutError:
            job.state, job.stage = "failed", "Generation took too long. Try a shorter song."
        except Exception:
            logging.exception("Generation failed")
            job.state, job.stage = "failed", "Couldn’t generate this map."
        finally:
            # Only the private result survives until the browser has imported it.
            for path in job.root.iterdir():
                if path.name != "map.qp" or job.state != "ready":
                    path.unlink()
        job.expiry = asyncio.get_running_loop().call_later(TTL_SECONDS, discard, key)

    def state(key):
        job = jobs[key]
        queued = [k for k, j in jobs.items() if j.state in ("running", "queued")]
        return web.json_response(
            dict(
                id=key,
                state=job.state,
                stage=job.stage,
                title=job.title,
                charts=job.charts,
                ahead=queued.index(key) if job.state == "queued" else 0,
            ),
            headers={"Cache-Control": "no-store"},
        )

    def key_for(request):
        key = request.match_info["key"]
        login = owner(request)
        if key not in jobs or jobs[key].owner != login:
            raise web.HTTPNotFound(text="This job has expired. Submit the song again.")
        return key

    async def create(request):
        # Cross-site forms cannot send this header. No CORS access is granted.
        if request.headers.get("X-Mapgen") != "1":
            raise web.HTTPForbidden(text="Open the player to create maps.")
        login = owner(request)
        active = Counter(j.owner for j in jobs.values() if j.state in ("queued", "running"))
        active.update(uploading)
        if active.total() >= MAX_ACTIVE or len(jobs) + uploading.total() >= MAX_STORED:
            raise web.HTTPTooManyRequests(text="The map queue is full. Try again in a few minutes.")
        if active[login] >= MAX_PER_USER:
            raise web.HTTPTooManyRequests(text="Wait for one of your two maps to finish.")
        levels = difficulties(request.query.get("level", "auto"))
        if request.content_type == "application/json" and not config.youtube:
            raise web.HTTPUnsupportedMediaType(text="Video links are disabled. Upload an audio file.")
        now = asyncio.get_running_loop().time()
        while history and history[0][0] <= now - 3600:
            history.popleft()
        if sum(user == login for _, user in history) >= MAX_HOURLY:
            raise web.HTTPTooManyRequests(text="You can submit up to 12 songs per hour.")
        # Reserve a slot before reading either kind of body.
        history.append((now, login))
        uploading[login] += 1
        try:
            async with asyncio.timeout(300):
                return await receive(request, levels, login)
        except TimeoutError:
            raise web.HTTPRequestTimeout(text="Upload timed out.")
        finally:
            uploading[login] -= 1
            if not uploading[login]:
                del uploading[login]

    async def receive(request, levels, login):
        video = ""
        if request.content_type == "application/json":
            if not request.content_length or request.content_length > 8192:
                raise web.HTTPBadRequest(text="Enter a single video link.")
            try:
                video = youtube_id((await request.json())["url"])
            except SongError as exc:
                raise web.HTTPBadRequest(text=str(exc)) from exc
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                raise web.HTTPBadRequest(text="Enter a YouTube video link.") from exc
        elif request.content_type != "application/octet-stream":
            raise web.HTTPUnsupportedMediaType(text="Choose a song file or YouTube link.")
        key = secrets.token_urlsafe(24)
        folder = Path(tempfile.mkdtemp(prefix="mapgen-job-"))
        name = "YouTube" if video else clean(request.query.get("title", "")) or "Untitled"
        job = Job(folder, name, levels, video, owner=login)
        try:
            if not video:
                size = 0
                with job.source.open("wb") as file:
                    async for chunk in request.content.iter_chunked(256 * 1024):
                        size += len(chunk)
                        if size > MAX_BYTES:
                            raise web.HTTPRequestEntityTooLarge(
                                max_size=MAX_BYTES, actual_size=size, text="Choose a song file up to 512 MB."
                            )
                        file.write(chunk)
                if not size:
                    raise web.HTTPBadRequest(text="This song file is empty.")
        except BaseException:
            job.source.unlink(missing_ok=True)
            folder.rmdir()
            raise
        jobs[key] = job
        job.task = asyncio.create_task(run(key))
        return state(key)

    async def status(request):
        return state(key_for(request))

    async def result(request):
        job = jobs[key_for(request)]
        if job.state != "ready":
            raise web.HTTPConflict(text="Your map is still being generated.")
        return web.FileResponse(
            job.root / "map.qp",
            headers={
                "Content-Disposition": 'attachment; filename="map.qp"',
                "Cache-Control": "private, no-store",
                "Content-Type": "application/octet-stream",
            },
        )

    async def remove(key):
        job = jobs[key]
        job.task.cancel()
        await asyncio.gather(job.task, return_exceptions=True)
        if key in jobs:
            discard(key)

    async def cancel(request):
        if request.headers.get("X-Mapgen") != "1":
            raise web.HTTPForbidden()
        await remove(key_for(request))
        return web.Response(status=204)

    async def shutdown(_):
        await asyncio.gather(*(remove(key) for key in list(jobs)))

    app.add_routes(
        [
            web.post("/jobs", create),
            web.get("/jobs/{key}", status),
            web.get("/jobs/{key}/map.qp", result),
            web.delete("/jobs/{key}", cancel),
        ]
    )
    app.on_shutdown.append(shutdown)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True, help="Absolute path of the model's Python interpreter")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--gpu-fraction", type=float, required=True)
    parser.add_argument("--youtube", action="store_true", help="Enable private video import")
    parser.add_argument("--port", type=int, default=4190)
    args = parser.parse_args()
    web.run_app(create_app(args), host="127.0.0.1", port=args.port, access_log=None)
