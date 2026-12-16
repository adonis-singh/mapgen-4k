"""One outbound worker for the public Mapgen queue. No listening socket."""
import asyncio
import logging
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from urllib.parse import quote, unquote

import aiohttp

from service import Job, SongError, clean, difficulties, youtube_id


async def process(client, response, config):
    lease = {"X-Lease": response.headers["X-Lease"]}
    levels = difficulties(response.headers["X-Levels"])
    title = clean(unquote(response.headers["X-Title"]))
    if not title or (isinstance(levels, list) and (not 1 <= len(levels) <= 3 or any(q < 1 or q > 30 for q in levels))):
        raise ValueError("Invalid job parameters")
    video = response.headers.get("X-Video", "")
    if video and youtube_id("https://youtu.be/" + video) != video:
        raise ValueError("Invalid video ID")
    data = await response.read()
    if not video and not 0 < len(data) <= 12 * 1024**2:
        raise ValueError("Invalid upload length")

    async def report(route, stage):
        async with client.post(route, headers={**lease, "X-Stage": quote(stage)}, allow_redirects=False) as res:
            if res.status == 404:
                return False
            if res.status != 204:
                raise RuntimeError(f"Queue returned {res.status}")
            return True

    with tempfile.TemporaryDirectory(prefix="mapgen-hosted-") as directory:
        job = Job(Path(directory), title, levels, video=video, hosted=True)
        if not video:
            job.source.write_bytes(data)
        task = asyncio.create_task(job.generate(config))
        try:
            async with asyncio.timeout(185):
                while not task.done():
                    await asyncio.wait([task], timeout=4)
                    if not task.done() and not await report("progress", job.stage):
                        return
                await task
        except SongError as exc:
            await report("error", str(exc))
            return
        except TimeoutError:
            await report("error", "Generation timed out. Try a shorter song.")
            return
        except Exception:
            logging.exception("Generation interrupted")
            await report("error", "Generation interrupted. Please try again.")
            return
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        async with client.post("finish", headers=lease, data=(job.root / "map.qp").read_bytes(),
                               allow_redirects=False) as res:
            if res.status not in (204, 404):
                raise RuntimeError(f"Result upload returned {res.status}")
            if res.status == 204:
                logging.info("Completed %d charts", len(job.charts))


async def main():
    key = os.environ.pop("GPU_KEY")
    url = os.environ["QUEUE_ORIGIN"]
    if not url.startswith(("https://", "http://127.0.0.1:")) or len(key) < 40:
        raise ValueError("Invalid queue configuration")
    cfg = SimpleNamespace(python=os.environ["ENGINE_PYTHON"], weights=os.environ["ENGINE_WEIGHTS"],
                          checkpoint=os.environ["ENGINE_MODEL"], gpu_fraction=.435)
    async with aiohttp.ClientSession(base_url=url + "/api/gpu/", headers={"Authorization": "Bearer " + key},
                                     timeout=aiohttp.ClientTimeout(total=30), auto_decompress=False,
                                     cookie_jar=aiohttp.DummyCookieJar()) as client:
        while True:
            try:
                async with client.post("claim", allow_redirects=False) as res:
                    if res.status == 200:
                        await process(client, res, cfg)
                        continue
                    if res.status != 204:
                        raise RuntimeError(f"Claim returned {res.status}")
                await asyncio.sleep(6)
            except (aiohttp.ClientError, TimeoutError, RuntimeError, ValueError):
                logging.exception("Public queue unavailable")
                await asyncio.sleep(15)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main())
