from __future__ import annotations

import asyncio
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from aiohttp.test_utils import AioHTTPTestCase

from service import Job, SongError, create_app, youtube_id


class VideoTests(unittest.TestCase):
    def test_video_forms(self):
        for url in [
            "https://music.youtube.com/watch?v=MnYcgUOvU-Y&list=example",
            "https://www.youtube.com/watch?t=11&v=MnYcgUOvU-Y",
            "youtu.be/MnYcgUOvU-Y?si=example",
            "https://m.youtube.com/shorts/MnYcgUOvU-Y",
            "https://youtube.com/live/MnYcgUOvU-Y",
        ]:
            self.assertEqual(youtube_id(url), "MnYcgUOvU-Y")
        for url in [
            "https://example.org/watch?v=MnYcgUOvU-Y",
            "file:///test",
            "youtube.com/playlist?list=a",
            "https://www.youtube.com/watch?v=short",
            "https://youtu.be/MnYcgUOvU-Y/more",
        ]:
            with self.assertRaises(SongError):
                youtube_id(url)


class QueueTests(AioHTTPTestCase):
    async def get_application(self):
        self.config = SimpleNamespace(youtube=True)
        return create_app(self.config)

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.client.session.headers["Tailscale-User-Login"] = "player@example.invalid"

    async def test_upload_only(self):
        self.config.youtube = False
        response = await self.client.post("/jobs?level=11", json={"url": "video"}, headers={"X-Mapgen": "1"})
        self.assertEqual(response.status, 415)

    async def test_private_results_and_budget(self):
        async def hold(job, config):
            await asyncio.Event().wait()

        with patch.object(Job, "generate", hold):
            first = await self.submit()
            second = await self.submit()
            full = await self.client.post("/jobs?level=12", data=b"song", headers={"X-Mapgen": "1"})
            self.assertEqual(full.status, 429)
            self.client.session.headers["Tailscale-User-Login"] = "other@example.invalid"
            self.assertEqual((await self.client.get(first)).status, 404)
            self.assertEqual((await self.client.get(first + "/map.qp")).status, 404)
            self.assertEqual((await self.client.delete(first, headers={"X-Mapgen": "1"})).status, 404)
            del self.client.session.headers["Tailscale-User-Login"]
            self.assertEqual((await self.client.get(first)).status, 403)
            self.client.session.headers["Tailscale-User-Login"] = "player@example.invalid"
            await self.remove(first)
            await self.remove(second)
            with patch("service.MAX_HOURLY", 2):
                capped = await self.client.post("/jobs?level=12", data=b"song", headers={"X-Mapgen": "1"})
                self.assertEqual(capped.status, 429)

    async def submit(self, levels="12"):
        result = await self.client.post(
            "/jobs", params={"title": "Track", "level": levels}, data=b"input", headers={"X-Mapgen": "1"}
        )
        self.assertEqual(result.status, 200)
        return "/jobs/" + (await result.json())["id"]

    async def remove(self, route):
        response = await self.client.delete(route, headers={"X-Mapgen": "1"})
        self.assertEqual(response.status, 204)

    async def test_video_error_and_empty_song(self):
        response = await self.client.post("/jobs", json={"url": "invalid"})
        self.assertEqual(response.status, 403)
        response = await self.client.post("/jobs?level=12", json={"url": "example.org"}, headers={"X-Mapgen": "1"})
        self.assertEqual(response.status, 400)
        response = await self.client.post("/jobs?level=12", data=b"", headers={"X-Mapgen": "1"})
        self.assertEqual(response.status, 400)

    async def test_invalid_difficulties(self):
        for value in ("", "set", "auto,12", "custom", "0", "-1", "9,9.0", "7,,12", "9, ", "9,NaN", "inf", "8;12", "1.1.1", "12.00001,12.00002"):
            with self.subTest(value=value):
                result = await self.client.post("/jobs", params={"level": value}, data=b"x", headers={"X-Mapgen": "1"})
                self.assertEqual(result.status, 400)

    async def test_default_and_relative_difficulties(self):
        jobs = asyncio.Queue()

        async def hold(job, config):
            await jobs.put(job.levels)
            await asyncio.Event().wait()

        with patch.object(Job, "generate", hold):
            for mode in (None, "auto", "easy", "hard"):
                result = await self.client.post("/jobs", params={"level": mode} if mode else {},
                                                data=b"song", headers={"X-Mapgen": "1"})
                self.assertEqual(result.status, 200)
                self.assertEqual(await jobs.get(), mode or "auto")
                await self.remove("/jobs/" + (await result.json())["id"])

    async def test_custom_levels_for_files_and_links(self):
        jobs = asyncio.Queue()

        async def hold(job, config):
            await jobs.put(job)
            await asyncio.Event().wait()

        with patch.object(Job, "generate", hold):
            one = await self.submit("17, 7.25, 10.75 13")
            self.assertEqual((await jobs.get()).levels, [17, 7.25, 10.75, 13])
            await self.remove(one)
            response = await self.client.post("/jobs?level=9.5,15", json={"url": "youtu.be/MnYcgUOvU-Y"}, headers={"X-Mapgen": "1"})
            self.assertEqual(response.status, 200)
            self.assertEqual((await jobs.get()).levels, [9.5, 15])
            await self.remove("/jobs/" + (await response.json())["id"])

    async def test_queue_and_cleanup(self):
        entered = asyncio.Queue()
        release = asyncio.Event()

        async def generate(job, config):
            job.state = "running"
            await entered.put(job)
            await release.wait()
            (job.root / "map.qp").write_bytes(b"pack")
            job.state = "ready"

        with patch.object(Job, "generate", generate):
            one = await self.submit()
            working = await entered.get()
            self.assertEqual(working.levels, [12.0])
            self.assertEqual(working.source.read_bytes(), b"input")
            two = await self.submit()
            status = await (await self.client.get(two)).json()
            self.assertEqual((status["state"], status["ahead"]), ("queued", 1))
            self.assertEqual((await self.client.get(two + "/map.qp")).status, 409)
            await self.remove(one)
            self.assertFalse(working.root.exists())
            second = await entered.get()
            release.set()
            await second.task
            self.assertFalse(second.source.exists())
            response = await self.client.get(two + "/map.qp")
            self.assertEqual(await response.read(), b"pack")
            await self.remove(two)
            self.assertFalse(second.root.exists())
            self.assertEqual((await self.client.get(two)).status, 404)

    async def test_unplayable_input_cleanup(self):
        done = asyncio.Queue()

        async def broken(job, config):
            await done.put(job)
            raise SongError("Unsupported track")

        with patch.object(Job, "generate", broken):
            route = await self.submit()
            job = await done.get()
            await job.task
            self.assertEqual((await (await self.client.get(route)).json())["stage"], "Unsupported track")
            self.assertFalse(job.source.exists())
            await self.remove(route)

    async def test_decode_audio_with_seekable_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            job = Job(Path(folder), "Untitled", [12.0])
            await job.command(
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=2",
                "-metadata",
                "title=Song",
                "-metadata",
                "artist=Artist",
                "-f",
                "mp4",
                "source",
                error="test fixture failed",
            )
            await job.prepare()
            self.assertEqual((job.title, job.artist), ("Song", "Artist"))
            self.assertTrue((job.root / "audio.mp3").is_file())
            self.assertFalse(job.source.exists())
