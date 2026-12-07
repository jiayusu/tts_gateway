"""Streaming spoken-text sanitizer for LLM-to-TTS pipelines.

Incrementally cleans Markdown formatting, reasoning `<think>...</think>` blocks,
fenced code blocks, URLs, and stage/action directives (`*laughs*`, `（微笑）`, `[sighs]`)
even when tokens are split arbitrarily across LLM delta chunks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_RE_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_RE_URL = re.compile(r"https?://\S+")
_RE_HEADING = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_RE_BULLET = re.compile(r"(?m)^\s*[-*+]\s+")
_RE_BOLD_ITALIC = re.compile(r"(\*{1,3}|_{1,3})(.+?)\1")
_RE_INLINE_CODE = re.compile(r"`([^`]*)`")
_RE_ACTION_PARENS = re.compile(
    r"((?<!\*)\*[^*\n]{1,24}\*(?!\*)|\[[^\]\n]{1,24}\]|（[^）\n]{1,24}）|\([^)\n]{1,24}\))"
)
_RE_EMOJI = re.compile(
    "["
    "\U0001F300-\U0001F9FF"
    "\U00002600-\U000027BF"
    "\U0001FA00-\U0001FAFF"
    "]+",
    flags=re.UNICODE,
)
_RE_MULTI_SPACE = re.compile(r"[ \t]{2,}")


@dataclass
class SanitizerConfig:
    strip_think_tags: bool = True
    strip_code_blocks: bool = True
    strip_markdown: bool = True
    strip_stage_actions: bool = True
    strip_urls: bool = True
    strip_emojis: bool = True


class StreamingTextSanitizer:
    """Stateful incremental sanitizer safe for token-by-token LLM output."""

    def __init__(self, config: SanitizerConfig | None = None) -> None:
        self._cfg = config or SanitizerConfig()
        self._in_think = False
        self._in_code_fence = False
        self._pending = ""

    def reset(self) -> None:
        self._in_think = False
        self._in_code_fence = False
        self._pending = ""

    def push(self, delta: str) -> str:
        """Feed a streaming text delta and return immediately speakable sanitized text."""
        if not delta:
            return ""
        self._pending += delta
        return self._process(flush=False)

    def flush(self) -> str:
        """Flush any remaining buffered text at end-of-turn."""
        return self._process(flush=True)

    def _process(self, *, flush: bool) -> str:
        out_parts: list[str] = []
        buf = self._pending
        self._pending = ""

        while buf:
            # 1. Inside <think>...</think> block
            if self._in_think:
                end_idx = buf.find("</think>")
                if end_idx == -1:
                    # Keep tail in case `</think>` is split across chunks
                    if not flush and len(buf) > 8:
                        self._pending = buf[-8:]
                    elif not flush:
                        self._pending = buf
                    return "".join(out_parts)
                buf = buf[end_idx + len("</think>") :]
                self._in_think = False
                continue

            # 2. Inside ```...``` fenced code block
            if self._in_code_fence:
                end_idx = buf.find("```")
                if end_idx == -1:
                    if not flush:
                        self._pending = buf[-3:]
                    return "".join(out_parts)
                buf = buf[end_idx + 3 :]
                self._in_code_fence = False
                continue

            # 3. Check for opening <think> or ```
            think_idx = buf.find("<think>") if self._cfg.strip_think_tags else -1
            fence_idx = buf.find("```") if self._cfg.strip_code_blocks else -1

            candidates = [i for i in (think_idx, fence_idx) if i != -1]
            if candidates:
                first = min(candidates)
                if first > 0:
                    out_parts.append(self._clean_inline(buf[:first]))
                if first == think_idx:
                    self._in_think = True
                    buf = buf[first + len("<think>") :]
                else:
                    self._in_code_fence = True
                    buf = buf[first + 3 :]
                continue

            # Hold back trailing partial `<think` / ```` or unclosed inline markers unless flushing
            if not flush:
                hold = self._holdback_len(buf)
                if hold > 0:
                    safe = buf[:-hold]
                    self._pending = buf[-hold:]
                    if safe:
                        out_parts.append(self._clean_inline(safe))
                    break

            out_parts.append(self._clean_inline(buf))
            buf = ""

        result = "".join(out_parts)
        return _RE_MULTI_SPACE.sub(" ", result)

    def _holdback_len(self, buf: str) -> int:
        # Hold back if buffer ends with partial `<think>` or ` ``` `
        for tag in ("<think>", "```"):
            for k in range(min(len(buf), len(tag) - 1), 0, -1):
                if buf.endswith(tag[:k]):
                    return k
        # Hold back unclosed inline stage-action or markdown link/bold when short
        for open_ch, close_ch in (("(", ")"), ("（", "）"), ("[", "]"), ("*", "*"), ("`", "`")):
            idx = buf.rfind(open_ch)
            if idx != -1 and close_ch not in buf[idx + 1 :] and len(buf) - idx <= 28:
                # For `*`, only hold back if odd count
                if open_ch == close_ch and buf.count(open_ch) % 2 == 0:
                    continue
                return len(buf) - idx
        return 0

    def _clean_inline(self, text: str) -> str:
        if not text:
            return ""
        s = text
        if self._cfg.strip_markdown:
            s = _RE_MD_LINK.sub(r"\1", s)
            s = _RE_HEADING.sub("", s)
            s = _RE_BULLET.sub("", s)
            s = _RE_INLINE_CODE.sub(r"\1", s)
        if self._cfg.strip_stage_actions:
            s = _RE_ACTION_PARENS.sub("", s)
        if self._cfg.strip_markdown:
            s = _RE_BOLD_ITALIC.sub(r"\2", s)
        if self._cfg.strip_urls:
            s = _RE_URL.sub("", s)
        if self._cfg.strip_emojis:
            s = _RE_EMOJI.sub("", s)
        if self._cfg.strip_markdown:
            s = s.replace("**", "").replace("__", "").replace("`", "")
        return s
