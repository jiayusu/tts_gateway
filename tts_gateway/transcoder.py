"""FFmpeg-based audio transcoder for automatic gateway format bridging."""

from __future__ import annotations

import asyncio
import shutil

from .types import AudioFormat, TTSGatewayError


class AudioTranscoder:
    """Converts audio buffers between canonical AudioFormats via FFmpeg."""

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

    async def transcode(
        self,
        audio_bytes: bytes,
        source_format: AudioFormat,
        target_format: AudioFormat,
    ) -> bytes:
        if source_format == target_format or not audio_bytes:
            return audio_bytes
        if not self._ffmpeg:
            raise TTSGatewayError("FFmpeg is not installed; cannot transcode audio.")

        cmd = [
            self._ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            *self._input_args(source_format),
            "-i",
            "pipe:0",
            *self._output_args(target_format),
            "pipe:1",
        ]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate(input=audio_bytes)
        if proc.returncode != 0:
            raise TTSGatewayError(
                f"FFmpeg transcode {source_format.value} -> {target_format.value} failed: "
                f"{stderr.decode('utf-8', 'ignore').strip()}"
            )
        return stdout
