"""Real-time Lip-Sync Viseme generator (Oculus / ARKit 15-viseme standard).

Supports two complementary sources so Lip-Sync works across ALL providers:
  1. Linguistic visemes from `WordTimestamp` (accurate phoneme/grapheme-to-viseme mapping
     with cross-segment cumulative audio offset alignment).
  2. Acoustic visemes directly from raw PCM16 frames (RMS energy + zero-crossing rate),
     guaranteeing smooth frame-locked mouth animation even for providers without word timestamps.
"""

from __future__ import annotations

import numpy as np

from .types import AudioFormat, VisemeEvent, WordTimestamp

# Grapheme -> Oculus 15-viseme table (English + Pinyin/Latin fallback)
_CHAR_VISEME_MAP: dict[str, str] = {
    "p": "PP",
    "b": "PP",
    "m": "PP",
    "f": "FF",
    "v": "FF",
    "t": "DD",
    "d": "DD",
    "l": "DD",
    "k": "kk",
    "g": "kk",
    "q": "kk",
    "c": "SS",
    "s": "SS",
    "z": "SS",
    "x": "SS",
    "j": "CH",
    "n": "nn",
    "r": "RR",
    "a": "aa",
    "e": "E",
    "i": "ih",
    "y": "ih",
    "o": "oh",
    "u": "ou",
    "w": "ou",
    "h": "aa",
}

_DIGRAPH_VISEME_MAP: dict[str, str] = {
    "th": "TH",
    "ch": "CH",
    "sh": "CH",
    "zh": "CH",
    "ng": "nn",
    "oo": "ou",
    "ee": "ih",
    "ou": "ou",
    "ai": "aa",
    "ao": "oh",
}

# Fallback cycle for CJK characters when no external G2P library is installed
_CJK_VISEME_CYCLE = ("aa", "ih", "oh", "E", "ou", "PP", "DD", "SS")


def word_to_visemes(word: str) -> list[str]:
    """Map a word or CJK token into a compact sequence of Oculus viseme IDs."""
    w = word.strip().lower()
    if not w:
        return ["sil"]
    visemes: list[str] = []
    i = 0
    n = len(w)
    while i < n:
        ch = w[i]
        if i + 1 < n and w[i : i + 2] in _DIGRAPH_VISEME_MAP:
            v = _DIGRAPH_VISEME_MAP[w[i : i + 2]]
            i += 2
        elif ch in _CHAR_VISEME_MAP:
            v = _CHAR_VISEME_MAP[ch]
            i += 1
        elif ord(ch) > 127 and ch.isalpha():
            # Deterministic CJK character -> viseme bucket
            v = _CJK_VISEME_CYCLE[ord(ch) % len(_CJK_VISEME_CYCLE)]
            i += 1
        else:
            i += 1
            continue
        if not visemes or visemes[-1] != v:
            visemes.append(v)
    return visemes or ["sil"]


def timestamps_to_visemes(
    timestamps: list[WordTimestamp],
    *,
    offset_ms: float = 0.0,
    segment_index: int = 0,
) -> list[VisemeEvent]:
    """Convert WordTimestamps into globally time-aligned VisemeEvents."""
    events: list[VisemeEvent] = []
    for ts in timestamps:
        v_seq = word_to_visemes(ts.word)
        start = ts.start_ms + offset_ms
        end = max(start + 20.0, ts.end_ms + offset_ms)
        step = (end - start) / len(v_seq)
        for idx, viseme in enumerate(v_seq):
            events.append(
                VisemeEvent(
                    viseme=viseme,
                    start_ms=round(start + idx * step, 2),
                    end_ms=round(start + (idx + 1) * step, 2),
                    weight=0.0 if viseme == "sil" else 1.0,
                    segment_index=segment_index,
                )
            )
    return events


def acoustic_viseme_from_pcm(
    pcm_bytes: bytes,
    audio_format: AudioFormat,
    *,
    start_ms: float,
    segment_index: int = 0,
) -> VisemeEvent | None:
    """Estimate a frame-locked VisemeEvent directly from a raw PCM16 audio frame.

    Uses RMS energy for mouth openness (`weight`) and zero-crossing rate (ZCR) to
    distinguish silence (`sil`), fricatives/sibilants (`SS`), mid vowels (`E`/`ih`),
    and open vowels (`aa`/`oh`).
    """
    if not pcm_bytes or audio_format not in (
        AudioFormat.PCM_16KHZ_16BIT,
        AudioFormat.PCM_24KHZ_16BIT,
        AudioFormat.PCM_44KHZ_16BIT,
    ):
        return None
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable < 2:
        return None
    samples = np.frombuffer(pcm_bytes[:usable], dtype="<i2").astype(np.float32) / 32768.0
    duration_ms = (samples.size / audio_format.sample_rate) * 1000.0
    rms = float(np.sqrt(np.mean(samples * samples)))

    if rms < 0.015:
        return VisemeEvent(
            viseme="sil",
            start_ms=round(start_ms, 2),
            end_ms=round(start_ms + duration_ms, 2),
            weight=0.0,
            segment_index=segment_index,
        )

    zcr = float(np.mean(np.abs(np.diff(np.signbit(samples).astype(np.float32)))))
    weight = round(min(1.0, rms * 3.2), 3)

    if zcr > 0.25:
        viseme = "SS"  # high-frequency sibilant / fricative
    elif rms > 0.18:
        viseme = "aa"  # wide open vowel
    elif zcr > 0.12:
        viseme = "ih"  # front vowel
    elif rms > 0.08:
        viseme = "oh"  # rounded vowel
    else:
        viseme = "E"

    return VisemeEvent(
        viseme=viseme,
        start_ms=round(start_ms, 2),
        end_ms=round(start_ms + duration_ms, 2),
        weight=weight,
        segment_index=segment_index,
    )
