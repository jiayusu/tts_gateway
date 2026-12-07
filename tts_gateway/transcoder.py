"""FFmpeg-based streaming & batch audio transcoder for automatic gateway format bridging."""

from __future__ import annotations

import asyncio
import shutil
import struct
from collections.abc import AsyncIterator

from .types import AudioFormat, TTSGatewayError


def strip_wav_header(data: bytes) -> bytes:
    """Strip a RIFF/WAVE header (up to and including the 'data' chunk header) if present."""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return data
    pos = 12
    n = len(data)
    while pos + 8 <= n:
        chunk_id = data[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", data, pos + 4)[0]
        pos += 8
        if chunk_id == b"data":
            return data[pos:]
        pos += chunk_size + (chunk_size & 1)
    return data


def build_wav_header(sample_rate: int, channels: int = 1, bits_per_sample: int = 16, data_size: int = 0xFFFFFFFF) -> bytes:
    """Build a standard 44-byte RIFF/WAVE PCM header (supports streaming unknown length)."""
    byte_rate = sample_rate * channels * (bits_per_sample // 8)
    block_align = channels * (bits_per_sample // 8)
    riff_size = 0xFFFFFFFF if data_size == 0xFFFFFFFF else 36 + data_size
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        data_size,
    )


class AudioTranscoder:
    """Converts audio buffers or live async byte streams between canonical AudioFormats via FFmpeg."""

    def __init__(self, ffmpeg_bin: str | None = None) -> None:
        self._ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")

    @property
    def available(self) -> bool:
        return self._ffmpeg is not None

    @staticmethod
    def _input_args(fmt: AudioFormat) -> list[str]:
        if fmt == AudioFormat.PCM_16KHZ_16BIT:
            return ["-f", "s16le", "-ar", "16000", "-ac", "1"]
        if fmt == AudioFormat.PCM_24KHZ_16BIT:
            return ["-f", "s16le", "-ar", "24000", "-ac", "1"]
        if fmt == AudioFormat.PCM_44KHZ_16BIT:
            return ["-f", "s16le", "-ar", "44100", "-ac", "1"]
        if fmt == AudioFormat.MULAW_8KHZ:
            return ["-f", "mulaw", "-ar", "8000", "-ac", "1"]
        if fmt in (AudioFormat.MP3_128KBPS, AudioFormat.MP3_24KHZ):
            return ["-f", "mp3"]
        if fmt == AudioFormat.WAV_24KHZ:
            return ["-f", "wav"]
        if fmt in (AudioFormat.OPUS_24KHZ, AudioFormat.OGG_OPUS):
            return ["-f", "ogg"]
        return []

    @staticmethod
    def _output_args(fmt: AudioFormat) -> list[str]:
        if fmt == AudioFormat.PCM_16KHZ_16BIT:
            return ["-f", "s16le", "-ar", "16000", "-ac", "1"]
        if fmt == AudioFormat.PCM_24KHZ_16BIT:
            return ["-f", "s16le", "-ar", "24000", "-ac", "1"]
        if fmt == AudioFormat.PCM_44KHZ_16BIT:
            return ["-f", "s16le", "-ar", "44100", "-ac", "1"]
        if fmt == AudioFormat.MULAW_8KHZ:
            return ["-f", "mulaw", "-ar", "8000", "-ac", "1"]
        if fmt == AudioFormat.MP3_128KBPS:
            return ["-f", "mp3", "-b:a", "128k", "-ar", "44100", "-ac", "1"]
        if fmt == AudioFormat.MP3_24KHZ:
            return ["-f", "mp3", "-b:a", "96k", "-ar", "24000", "-ac", "1"]
        if fmt == AudioFormat.WAV_24KHZ:
            return ["-f", "wav", "-ar", "24000", "-ac", "1"]
        if fmt in (AudioFormat.OPUS_24KHZ, AudioFormat.OGG_OPUS):
            return ["-f", "ogg", "-c:a", "libopus", "-ar", "24000", "-ac", "1"]
        raise TTSGatewayError(f"Unsupported output format for transcoding: {fmt}")

    def _build_cmd(self, source_format: AudioFormat, target_format: AudioFormat, streaming: bool = False) -> list[str]:
        assert self._ffmpeg is not None
        cmd = [
            self._ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            *self._input_args(source_format),
            "-i",
            "pipe:0",
        ]
        if streaming:
            cmd.extend(["-flush_packets", "1"])
        cmd.extend([*self._output_args(target_format), "pipe:1"])
        return cmd

    async def transcode(
        self,
        audio_bytes: bytes,
        source_format: AudioFormat,
        target_format: AudioFormat,
    ) -> bytes:
        """Batch transcode an in-memory audio buffer."""
        if source_format == target_format or not audio_bytes:
            return audio_bytes
        if not self._ffmpeg:
            raise TTSGatewayError("FFmpeg is not installed; cannot transcode audio.")

        cmd = self._build_cmd(source_format, target_format, streaming=False)
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await proc.communicate(input=audio_bytes)
        except BaseException:
            proc.kill()
            await proc.wait()
            raise
        if proc.returncode != 0:
            raise TTSGatewayError(
                f"FFmpeg transcode {source_format.value} -> {target_format.value} failed: "
                f"{stderr.decode('utf-8', 'ignore').strip()}"
            )
        return stdout

    async def transcode_stream(
        self,
        chunks: AsyncIterator[bytes],
        source_format: AudioFormat,
        target_format: AudioFormat,
        chunk_size: int = 4096,
    ) -> AsyncIterator[bytes]:
        """True streaming transcode: feeds stdin and yields stdout incrementally with zero full-buffer wait."""
        if source_format == target_format:
            first_wav = True
            async for chunk in chunks:
                if not chunk:
                    continue
                if source_format == AudioFormat.WAV_24KHZ:
                    if first_wav:
                        first_wav = False
                        yield chunk
                    else:
                        stripped = strip_wav_header(chunk)
                        if stripped:
                            yield stripped
                else:
                    yield chunk
            return

        # Fast-path zero-subprocess streaming for PCM_24KHZ_16BIT -> WAV_24KHZ
        if source_format == AudioFormat.PCM_24KHZ_16BIT and target_format == AudioFormat.WAV_24KHZ:
            sent_header = False
            async for chunk in chunks:
                if not chunk:
                    continue
                if not sent_header:
                    sent_header = True
                    yield build_wav_header(sample_rate=24000, channels=1, bits_per_sample=16)
                yield chunk
            return

        if not self._ffmpeg:
            raise TTSGatewayError("FFmpeg is not installed; cannot transcode audio stream.")

        cmd = self._build_cmd(source_format, target_format, streaming=True)
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

        writer_error: list[BaseException] = []

        async def _writer() -> None:
            first_wav = True
            try:
                async for chunk in chunks:
                    if not chunk:
                        continue
                    data = chunk
                    if source_format == AudioFormat.WAV_24KHZ:
                        if first_wav:
                            first_wav = False
                        else:
                            data = strip_wav_header(chunk)
                    if data:
                        proc.stdin.write(data)  # type: ignore[union-attr]
                        await proc.stdin.drain()  # type: ignore[union-attr]
            except (BrokenPipeError, ConnectionResetError):
                pass
            except BaseException as exc:
                writer_error.append(exc)
            finally:
                try:
                    proc.stdin.close()  # type: ignore[union-attr]
                    await proc.stdin.wait_closed()  # type: ignore[union-attr]
                except Exception:
                    pass

        writer_task = asyncio.create_task(_writer())
        stderr_task = asyncio.create_task(proc.stderr.read())
        try:
            while True:
                out_chunk = await proc.stdout.read(chunk_size)
                if not out_chunk:
                    break
                yield out_chunk
            await writer_task
            rc = await proc.wait()
            stderr_bytes = await stderr_task
            if writer_error:
                raise writer_error[0]
            if rc != 0:
                raise TTSGatewayError(
                    f"FFmpeg stream transcode {source_format.value} -> {target_format.value} failed: "
                    f"{stderr_bytes.decode('utf-8', 'ignore').strip()}"
                )
        finally:
            if not writer_task.done():
                writer_task.cancel()
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                await proc.wait()
            await asyncio.gather(writer_task, stderr_task, return_exceptions=True)
