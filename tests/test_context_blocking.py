import json
import unittest
from unittest.mock import AsyncMock, patch

import httpx
from starlette.requests import Request

import app
from context_blocking import add_stream_report, filter_context


class ContextFilteringTests(unittest.TestCase):
    def test_switch_applies_to_earlier_messages_and_all_text_parts(self):
        image = {"type": "image_url", "image_url": {"url": "<context>image</context>"}}
        payload = {"messages": [
            {"role": "system", "content": "before<context>outer<context>inner</context>\nend</context>after"},
            {"role": "user", "content": [image, {"type": "text", "text": "<context></context>ask"}]},
            {"role": "assistant", "content": "answer<context>unclosed"},
            {"role": "user", "content": "<context>hidden <block-context /></context>go<block-context/>"},
        ]}
        cleaned, report = filter_context(payload)
        self.assertEqual([message["content"] for message in cleaned["messages"]], [
            "beforeafter", [image, {"type": "text", "text": "ask"}], "answer<context>unclosed", "go",
        ])
        self.assertEqual(report, "\n\n<blocked-context>Removed 4 context blocks: "
                         "2 from message 1 (system), 1 from message 2 (user), "
                         "1 from message 4 (user).</blocked-context>")
        self.assertEqual(payload["messages"][1]["content"][1]["text"], "<context></context>ask")

    def test_history_report_is_removed_without_blocking_context(self):
        payload = {"messages": [
            {"role": "assistant", "content": "answer\n\n<blocked-context>Removed 0 context blocks.</blocked-context>"},
            {"role": "user", "content": "<context>keep</context>"},
        ]}
        cleaned, report = filter_context(payload)
        self.assertIsNone(report)
        self.assertEqual(cleaned["messages"][0]["content"], "answer")
        self.assertEqual(cleaned["messages"][1], payload["messages"][1])
        _, report = filter_context({"messages": [{"role": "system", "content": "<block-context/>"}]})
        self.assertEqual(report, "\n\n<blocked-context>Removed 0 context blocks.</blocked-context>")


class ChunkedResponse(httpx.AsyncByteStream):
    def __init__(self, data):
        self.data = data

    async def __aiter__(self):
        for byte in self.data:
            yield bytes([byte])


def completion_chunk(index, delta, finish_reason=None):
    return b"data: " + json.dumps({
        "id": "test", "object": "chat.completion.chunk",
        "choices": [{"index": index, "delta": delta, "finish_reason": finish_reason}],
    }, ensure_ascii=False).encode() + b"\r\n\r\n"


class ContextProxyTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def request(payload):
        async def receive():
            return {"type": "http.request", "body": json.dumps(payload).encode(), "more_body": False}

        return Request({"type": "http", "method": "POST", "headers": []}, receive)

    async def test_filters_before_capture_and_extension_and_annotates_json(self):
        payload = {"model": "model", "messages": [
            {"role": "system", "content": "base<context><system-extension>secret</system-extension></context>"},
            {"role": "user", "content": "<capture-content/><block-context/><system-extension>extra</system-extension>go"},
        ]}

        def upstream(request):
            self.assertEqual(json.loads(request.content)["messages"], [
                {"role": "system", "content": "base\n\nextra"},
                {"role": "user", "content": "go"},
            ])
            return httpx.Response(200, json={"choices": [
                {"message": {"role": "assistant", "content": "reply"}},
                {"message": {"role": "assistant", "content": ""}},
                {"message": {"role": "assistant", "content": "partial"}, "finish_reason": "error"},
                {"message": {"role": "assistant", "content": None, "tool_calls": [{"id": "call"}]}},
            ]})

        client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        with (patch("app.verify_proxy_api_key", return_value="key"),
              patch("app.submit_prompt_capture", new_callable=AsyncMock) as capture,
              patch("app.httpx.AsyncClient", return_value=client)):
            response = await app.chat_completions_proxy(self.request(payload))
        capture.assert_awaited_once_with("model", [{"message_index": 0, "text_parts": ["base\n\nextra"]}])
        choices = json.loads(response.body)["choices"]
        self.assertEqual(choices[0]["message"]["content"],
                         "reply\n\n<blocked-context>Removed 1 context block: 1 from message 1 (system).</blocked-context>")
        self.assertEqual([choice["message"]["content"] for choice in choices[1:]], ["", "partial", None])

    async def test_stream_keeps_upstream_frames_and_adds_report_before_finish(self):
        prefix = b": heartbeat\r\n\r\n" + completion_chunk(0, {"content": "café"})
        tool_only = completion_chunk(1, {"tool_calls": [{"index": 0}]}) + completion_chunk(1, {}, "tool_calls")
        finish = completion_chunk(0, {}, "stop")
        suffix = b'data: {"choices":[],"usage":{"total_tokens":10}}\r\n\r\ndata: [DONE]\r\n\r\n'
        report = "\n\n<blocked-context>Removed 0 context blocks.</blocked-context>"

        def upstream(request):
            self.assertEqual(json.loads(request.content)["messages"], [{"role": "user", "content": "go"}])
            return httpx.Response(200, stream=ChunkedResponse(prefix + tool_only + finish + suffix),
                                  headers={"content-type": "text/event-stream"})

        client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        payload = {"stream": True, "messages": [{"role": "user", "content": "go<block-context/>"}]}
        with (patch("app.verify_proxy_api_key", return_value="key"),
              patch("app.httpx.AsyncClient", return_value=client)):
            response = await app.chat_completions_proxy(self.request(payload))
            body = b"".join([chunk async for chunk in response.body_iterator])
        self.assertEqual(body, prefix + tool_only + completion_chunk(0, {"content": report}).replace(b"\r\n", b"\n")
                         + finish + suffix)

    async def test_stream_handles_last_text_and_finish_in_same_event(self):
        bom = b"\xef\xbb\xbf"
        source = ChunkedResponse(bom + completion_chunk(0, {"content": "answer"}, "stop") + b"data: [DONE]\n\n")
        chunks = [chunk async for chunk in add_stream_report(source.__aiter__(), " report")]
        self.assertEqual(chunks[0], bom + completion_chunk(0, {"content": "answer report"}, "stop"))
        self.assertEqual(chunks[1], b"data: [DONE]\n\n")

    async def test_stream_skips_reports_after_an_error_event_or_for_empty_assistant_text(self):
        for original in (
            completion_chunk(0, {"content": "answer"}) + b"event: error\ndata: upstream failure\n\n",
            completion_chunk(0, {"role": "assistant", "content": ""}) + completion_chunk(0, {}, "stop"),
        ):
            original += b"data: [DONE]\n\n"
            chunks = add_stream_report(ChunkedResponse(original).__aiter__(), " report")
            self.assertEqual(b"".join([chunk async for chunk in chunks]), original)

    async def test_stream_does_not_report_when_upstream_event_is_truncated(self):
        original = completion_chunk(0, {"content": "answer"}) + completion_chunk(0, {}, "stop").rstrip()
        chunks = add_stream_report(ChunkedResponse(original).__aiter__(), " report")
        self.assertEqual(b"".join([chunk async for chunk in chunks]), original)
