"""FFmpeg stereo decoding shared by transcription, corpus features and generation."""
import io
import subprocess

import numpy as np


def audio_payload(data: bytes):
    # Pipes cannot seek back across cover art larger than FFmpeg's 1 MiB
    # format probe. Keep gapless timing tags (iTunSMPB) on MPEG payloads.
    if data.startswith(b"ID3") and len(data) >= 10:
        a, b, c, d = data[6:10]
        start = 10 + (a << 21) + (b << 14) + (c << 7) + d
        if data[3] == 4 and data[5] & 0x10:
            start += 10  # v2.4 footer is excluded from the synchsafe tag size.
        if start > 1 << 20 and data[start:start+1] == b"\xff":
            from mutagen.id3 import ID3
            buf = io.BytesIO()
            tags = ID3(io.BytesIO(data))
            tags.delall("APIC")
            tags.save(buf, padding=lambda _: 0)
            return buf.getvalue() + data[start:]
        if data[start:start+4] == b"RIFF" and data[start+8:start+12] == b"WAVE":
            return data[start:]
    return data


def decode(data: bytes):
    raw = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-threads", "1",
                          "-i", "pipe:0", "-map", "0:a:0", "-ar", "44100", "-ac", "2",
                          "-f", "f32le", "-"], input=audio_payload(data), capture_output=True, check=True).stdout
    return np.frombuffer(raw, "<f4").reshape(-1, 2).T.copy()
