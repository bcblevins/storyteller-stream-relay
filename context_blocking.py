"""Request filtering and response annotations for the external completion proxy."""

from collections.abc import AsyncIterator, Iterator
import json
import re
from typing import Any


_SWITCH = re.compile(r"<block-context\s*/>")
_CONTEXT_TAG = re.compile(r"</?context>")
_REPORT_TAG = "blocked-context"
_REPORT = re.compile(rf"(?:\n\n)?<{_REPORT_TAG}>[^<]*</{_REPORT_TAG}>")
_ROLES = ("system", "developer", "user", "assistant", "tool", "function")
_SSE_BOUNDARY = re.compile(rb"(?:\r\n|\r(?!\n)|(?<!\r)\n){2}")
_UTF8_BOM = b"\xef\xbb\xbf"


def _text_fields(message: dict[str, Any]) -> Iterator[tuple[int | None, str]]:
    content = message.get("content")
    if isinstance(content, str):
        yield None, content
    elif isinstance(content, list):
        for index, part in enumerate(content):
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                yield index, part["text"]


def _remove_context(text: str) -> tuple[str, int]:
    openings = []
    spans = []
    count = 0
    for tag in _CONTEXT_TAG.finditer(text):
        if tag[0] == "<context>":
            openings.append(tag.start())
        elif openings:
            start = openings.pop()
            # Count nested pairs, but remove overlapping text only once.
            while spans and spans[-1][0] > start:
                spans.pop()
            spans.append((start, tag.end()))
            count += 1

    if not spans:
        return text, 0
    retained = []
    end = 0
    for start, next_end in spans:
        retained.append(text[end:start])
        end = next_end
    retained.append(text[end:])
    return "".join(retained), count


def filter_context(payload: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    """Strip previous reports and, when requested, remove context and report its locations."""
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return payload, None

    enabled = any(
        _SWITCH.search(text)
        for message in messages if isinstance(message, dict)
        for _, text in _text_fields(message)
    )
    updated = list(messages)
    locations = []
    total = 0
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        count = 0
        for part_index, text in _text_fields(message):
            cleaned = text
            if enabled:
                cleaned, removed = _remove_context(cleaned)
                count += removed
                cleaned = _SWITCH.sub("", cleaned)
            cleaned = _REPORT.sub("", cleaned)
            if cleaned == text:
                continue
            if part_index is None:
                content = cleaned
            else:
                if content is message["content"]:
                    content = list(content)
                content[part_index] = {**content[part_index], "text": cleaned}
        if content is not message.get("content"):
            updated[index] = {**message, "content": content}
        if count:
            total += count
            role = message.get("role")
            role_label = f" ({role})" if role in _ROLES else ""
            locations.append(f"{count} from message {index + 1}{role_label}")

    report = None
    if enabled:
        noun = "block" if total == 1 else "blocks"
        details = f": {', '.join(locations)}" if locations else ""
        report = f"\n\n<{_REPORT_TAG}>Removed {total} context {noun}{details}.</{_REPORT_TAG}>"
    return {**payload, "messages": updated}, report


def add_completion_report(body: bytes, report: str) -> bytes:
    try:
        completion = json.loads(body)
    except ValueError:
        return body
    if not isinstance(completion, dict) or completion.get("error") or not isinstance(completion.get("choices"), list):
        return body

    changed = False
    for choice in completion["choices"]:
        message = choice.get("message") if isinstance(choice, dict) else None
        if (isinstance(message, dict) and choice.get("finish_reason") != "error" and message.get("role") == "assistant"
                and isinstance(message.get("content"), str) and message["content"]):
            message["content"] += report
            changed = True
    return json.dumps(completion).encode() if changed else body


async def _sse_events(chunks: AsyncIterator[bytes]) -> AsyncIterator[tuple[bytes, bool]]:
    """Yield complete SSE events regardless of where the upstream splits its bytes."""
    pending = bytearray()
    async for chunk in chunks:
        search_start = max(0, len(pending) - 3)
        pending.extend(chunk)
        consumed = 0
        for boundary in _SSE_BOUNDARY.finditer(pending, search_start):
            end = boundary.end()
            # A CR at the end of a chunk could be the start of a CRLF.
            if end == len(pending) and pending[-1] == 13:
                break
            yield bytes(pending[consumed:end]), True
            consumed = end
        del pending[:consumed]
    if pending:
        boundary = _SSE_BOUNDARY.search(pending, max(0, len(pending) - 4))
        yield bytes(pending), boundary is not None and boundary.end() == len(pending)


def _sse_fields(lines: list[bytes]) -> tuple[list[int], bytes, bytes]:
    data_lines = []
    data = []
    event_type = b""
    for index, line in enumerate(lines):
        field, _, value = line.rstrip(b"\r\n").partition(b":")
        if field == b"data":
            data_lines.append(index)
            data.append(value.removeprefix(b" "))
        elif field == b"event":
            event_type = value.removeprefix(b" ")
    return data_lines, b"\n".join(data), event_type


def _report_chunk(chunk: dict[str, Any], indexes: list[int], report: str) -> bytes:
    metadata = {key: chunk[key] for key in ("id", "object", "created", "model", "system_fingerprint", "service_tier")
                if key in chunk}
    metadata["choices"] = [
        {"index": index, "delta": {"content": report}, "finish_reason": None} for index in indexes
    ]
    return b"data: " + json.dumps(metadata).encode() + b"\n\n"


async def add_stream_report(chunks: AsyncIterator[bytes], report: str) -> AsyncIterator[bytes]:
    pending_choices: dict[int, None] = {}
    last_chunk = {}
    first_event = True
    stream_failed = False
    async for event, complete in _sse_events(chunks):
        if not complete or stream_failed:
            yield event
            continue
        bom = _UTF8_BOM if first_event and event.startswith(_UTF8_BOM) else b""
        first_event = False
        lines = event[len(bom):].splitlines(keepends=True)
        data_lines, data, event_type = _sse_fields(lines)
        if event_type == b"error":
            stream_failed = True
            yield event
            continue
        if data == b"[DONE]":
            if pending_choices:
                yield _report_chunk(last_chunk, list(pending_choices), report)
            pending_choices.clear()
        elif data:
            try:
                chunk = json.loads(data)
            except ValueError:
                chunk = None
            if isinstance(chunk, dict) and chunk.get("error"):
                stream_failed = True
            elif isinstance(chunk, dict) and isinstance(chunk.get("choices"), list) and chunk["choices"]:
                last_chunk = chunk
                finished = []
                changed = False
                for choice in chunk["choices"]:
                    if not isinstance(choice, dict) or type(choice.get("index")) is not int:
                        continue
                    index = choice["index"]
                    delta = choice.get("delta")
                    has_text = isinstance(delta, dict) and isinstance(delta.get("content"), str)
                    if has_text and delta["content"]:
                        pending_choices[index] = None
                    if choice.get("finish_reason") is None or index not in pending_choices:
                        continue
                    del pending_choices[index]
                    if choice["finish_reason"] == "error":
                        continue
                    if has_text:
                        delta["content"] += report
                        changed = True
                    else:
                        finished.append(index)
                if finished:
                    yield _report_chunk(chunk, finished, report)
                if changed:
                    # Preserve the SSE fields around the provider's data.
                    first, *rest = data_lines
                    ending = lines[first][len(lines[first].rstrip(b"\r\n")):]
                    lines[first] = b"data: " + json.dumps(chunk).encode() + ending
                    for index in rest:
                        lines[index] = b""
                    event = bom + b"".join(lines)
        yield event
