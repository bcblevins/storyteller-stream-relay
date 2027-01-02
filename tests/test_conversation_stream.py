import json
import unittest
from unittest.mock import AsyncMock, patch

import app as relay_app


class _StreamRequest:
    def __init__(self, disconnect_after_checks=None):
        self.disconnect_after_checks = disconnect_after_checks
        self.disconnect_checks = 0

    async def is_disconnected(self):
        self.disconnect_checks += 1
        return (
            self.disconnect_after_checks is not None
            and self.disconnect_checks >= self.disconnect_after_checks
        )


class ConversationStreamTests(unittest.IsolatedAsyncioTestCase):
    async def _run_stream(self, chunks, *, payload=None, request=None, bot_settings=None):
        payload = payload or {
            "conversation_id": 123,
            "messages": [{"role": "user", "content": "Tell me a story."}],
        }
        request = request or _StreamRequest()
        forwarded = {}
        completion_request = {}

        async def fake_stream(**kwargs):
            forwarded.update(kwargs)
            for chunk in chunks:
                if isinstance(chunk, Exception):
                    raise chunk
                yield chunk

        def fake_build_completion_request_kwargs(**kwargs):
            completion_request.update(kwargs)
            return build_kwargs(**kwargs)

        build_kwargs = relay_app.build_completion_request_kwargs
        with (
            patch("app.verify_jwt", AsyncMock(return_value=("user-1", "token"))),
            patch("app.resolve_stream_bot", AsyncMock(return_value={
                "id": 9,
                "access_key": "key",
                "model": "model",
                "temperature": 0.2,
                **(bot_settings or {}),
            })),
            patch("app.openai_service.initialize_with_config", AsyncMock()),
            patch("app.openai_service.create_chat_completion_stream", fake_stream),
            patch("app.build_completion_request_kwargs", side_effect=fake_build_completion_request_kwargs),
            patch("app.EventSourceResponse", side_effect=lambda generator, **kwargs: generator),
            patch("supabase._rest_post", AsyncMock()) as rest_post_mock,
        ):
            generator = await relay_app._stream_conversation(request, payload)
            events = [event async for event in generator]

        return events, forwarded, rest_post_mock, completion_request

    async def test_success_streams_tokens_and_done_without_persistence_ids(self):
        events, forwarded, rest_post_mock, _ = await self._run_stream([
            {"reasoning": "thinking"},
            {"content": "Once "},
            {"content": "upon a time"},
            {"finish_reason": "stop", "native_finish_reason": "STOP"},
        ])

        self.assertEqual([event["event"] for event in events], ["reasoning", "token", "token", "done"])
        self.assertEqual(events[1]["data"], "Once ")
        done_payload = json.loads(events[-1]["data"])
        self.assertEqual(done_payload, {})
        self.assertEqual(forwarded["messages"], [{"role": "user", "content": "Tell me a story."}])
        rest_post_mock.assert_not_awaited()

    async def test_empty_plain_reply_preserves_only_available_finish_codes(self):
        for chunks, codes in [
            ([], {}),
            ([{"finish_reason": "stop"}], {"finish_reason": "stop"}),
            ([{"reasoning": "Thinking"}, {"finish_reason": "length"}, {"native_finish_reason": "MAX_TOKENS"}],
             {"finish_reason": "length", "native_finish_reason": "MAX_TOKENS"}),
            ([{"content": " \n"}, {"finish_reason": "content_filter", "native_finish_reason": "SAFETY"}],
             {"finish_reason": "content_filter", "native_finish_reason": "SAFETY"}),
        ]:
            with self.subTest(codes=codes):
                events, _, _, _ = await self._run_stream(chunks)
                terminals = [event for event in events if event["event"] in ("error", "done")]
                self.assertEqual(terminals, [events[-1]])
                self.assertEqual(events[-1]["event"], "done")
                self.assertEqual(json.loads(events[-1]["data"]), codes)

    async def test_plain_turn_forwards_effort_and_omits_the_default_override(self):
        bot = {"access_path": "https://openrouter.ai/api/v1", "model": "openrouter/auto"}
        with patch("app.build_transform_config", return_value=relay_app.TransformConfig(force_reasoning_enabled=False)):
            events, forwarded, _, _ = await self._run_stream(
                [{"error": "This model requires reasoning"}],
                bot_settings={**bot, "reasoning_effort": "none"},
            )
            _, default, _, _ = await self._run_stream([], bot_settings=bot)

        self.assertEqual(forwarded["extra_body"]["reasoning"], {"effort": "none"})
        self.assertNotIn("reasoning", default.get("extra_body", {}))
        self.assertEqual([event["event"] for event in events], ["error"])
        self.assertEqual(json.loads(events[0]["data"]), {"error": "This model requires reasoning"})

    async def test_model_error_is_terminal_and_not_followed_by_done(self):
        events, _, rest_post_mock, _ = await self._run_stream([
            {"content": "Partial"},
            {"error": "provider failed"},
            {"content": "ignored"},
        ])

        self.assertEqual([event["event"] for event in events], ["token", "error"])
        self.assertEqual(json.loads(events[-1]["data"]), {"error": "provider failed"})
        rest_post_mock.assert_not_awaited()

    async def test_model_exception_is_terminal_error_not_done(self):
        events, _, rest_post_mock, _ = await self._run_stream([
            {"content": "Partial"},
            RuntimeError("provider exploded"),
        ])

        self.assertEqual([event["event"] for event in events], ["token", "error"])
        self.assertEqual(json.loads(events[-1]["data"]), {"error": "provider exploded"})
        rest_post_mock.assert_not_awaited()

    async def test_disconnect_emits_nothing_and_writes_nothing(self):
        events, _, rest_post_mock, _ = await self._run_stream(
            [{"content": "Partial"}],
            request=_StreamRequest(disconnect_after_checks=1),
        )

        self.assertEqual(events, [])
        rest_post_mock.assert_not_awaited()

    async def test_ignores_legacy_persistence_fields(self):
        payload = {
            "conversation_id": 123,
            "stream_id": "legacy-stream",
            "is_alternative": True,
            "alternative_id": 456,
            "messages": [{"role": "user", "content": "Regenerate this."}],
        }

        events, forwarded, rest_post_mock, _ = await self._run_stream(
            [{"content": "Replacement"}],
            payload=payload,
        )

        self.assertEqual([event["event"] for event in events], ["token", "done"])
        self.assertEqual(json.loads(events[-1]["data"]), {})
        self.assertEqual(forwarded["messages"], payload["messages"])
        rest_post_mock.assert_not_awaited()

    async def test_applies_system_injection_tag_before_streaming(self):
        payload = {
            "conversation_id": 123,
            "messages": [
                {
                    "role": "system",
                    "content": "Base instructions. <injection>Use a concise answer.</injection>",
                },
                {"role": "user", "content": "Explain this."},
            ],
        }
        config = relay_app.TransformConfig(enable_system_injection_tag=True)

        with patch("app.build_transform_config", return_value=config):
            events, forwarded, rest_post_mock, completion_request = await self._run_stream([
                {"content": "Done"},
            ], payload=payload)

        self.assertEqual([event["event"] for event in events], ["token", "done"])
        self.assertEqual(forwarded["messages"][0]["content"], "Base instructions.")
        self.assertEqual(
            forwarded["messages"][1]["content"],
            "Explain this.\n\nUse a concise answer.",
        )
        self.assertEqual(completion_request["payload"]["messages"], forwarded["messages"])
        rest_post_mock.assert_not_awaited()

    async def test_passes_parsed_thinking_control_to_completion_builder(self):
        payload = {
            "conversation_id": 123,
            "messages": [
                {"role": "system", "content": "<thinking>disabled</thinking>"},
                {"role": "user", "content": "Explain this."},
            ],
        }
        config = relay_app.TransformConfig(enable_system_thinking_tag=True)

        with patch("app.build_transform_config", return_value=config):
            _, forwarded, _, completion_request = await self._run_stream([
                {"content": "Done"},
            ], payload=payload)

        self.assertEqual(forwarded["messages"][0]["content"], "")
        self.assertEqual(
            completion_request["payload"]["_relay_thinking_control"],
            {"enabled": False, "effort": None},
        )


class ConversationToolStreamTests(unittest.IsolatedAsyncioTestCase):
    """Tools on the conversation route.

    Tools are a capability of a generation request, not a property of the
    Creator surface. This path must behave exactly like the plain conversation
    stream in the one way that matters most: it writes nothing.
    """

    async def _run_tool_stream(self, chunks, *, payload=None, request=None, bot_settings=None):
        payload = payload or {
            "conversation_id": 123,
            "messages": [{"role": "user", "content": "Who rules here?"}],
            "tools": [{
                "type": "function",
                "function": {"name": "search_world_entries", "parameters": {"type": "object"}},
            }],
            "tool_choice": "auto",
        }
        request = request or _StreamRequest()
        forwarded = {}

        async def fake_tool_stream(**kwargs):
            forwarded.update(kwargs)
            for chunk in chunks:
                if isinstance(chunk, Exception):
                    raise chunk
                yield chunk

        with (
            patch("app.verify_jwt", AsyncMock(return_value=("user-1", "token"))),
            patch("app.resolve_stream_bot", AsyncMock(return_value={
                "id": 9,
                "access_key": "key",
                "model": "model",
                "temperature": 0.2,
                **(bot_settings or {}),
            })),
            patch("app.openai_service.initialize_with_config", AsyncMock()),
            patch("app.openai_service.create_chat_completion_tool_stream", fake_tool_stream),
            patch("app.build_completion_request_kwargs", wraps=relay_app.build_completion_request_kwargs),
            patch("app.EventSourceResponse", side_effect=lambda generator, **kwargs: generator),
            patch("supabase._rest_post", AsyncMock()) as rest_post_mock,
        ):
            tool_payload = relay_app.ToolStreamRequest.model_validate(
                {**payload, "mode": "native_tools"}
            )
            generator = await relay_app._stream_conversation_tool_mode(request, payload, tool_payload)
            events = [event async for event in generator]

        return events, forwarded, rest_post_mock

    async def test_tool_turn_forwards_effort_for_the_resolved_demo_model(self):
        bot = {
            "is_openrouter": True, "openrouter_key": "demo",
            "reasoning_effort": "high",
        }
        _, forwarded, _ = await self._run_tool_stream([], bot_settings=bot)
        self.assertEqual(forwarded["model"], relay_app.settings.OPENROUTER_DEMO_MODEL)
        self.assertEqual(forwarded["extra_body"]["reasoning"], {"effort": "high"})

    async def test_forwards_tools_to_the_provider(self):
        _, forwarded, _ = await self._run_tool_stream([{"content": "Thinking."}])

        self.assertEqual(forwarded["tools"][0]["function"]["name"], "search_world_entries")
        self.assertEqual(forwarded["tool_choice"], "auto")
        self.assertEqual(forwarded["messages"], [{"role": "user", "content": "Who rules here?"}])

    async def test_streams_tokens_and_persists_nothing(self):
        events, _, rest_post_mock = await self._run_tool_stream([
            {"content": "The Compact "},
            {"content": "rules it."},
        ])

        self.assertEqual([event["event"] for event in events], ["token", "token", "done"])
        self.assertEqual(events[0]["data"], "The Compact ")
        rest_post_mock.assert_not_awaited()

    async def test_emits_tool_call_events(self):
        events, _, rest_post_mock = await self._run_tool_stream([
            {"tool_calls": [{
                "index": 0,
                "id": "call-1",
                "function": {"name": "search_world_entries", "arguments": '{"query":"reach"}'},
            }]},
            {"finish_reason": "tool_calls"},
        ])

        event_names = [event["event"] for event in events]
        self.assertIn("tool_call_start", event_names)
        self.assertIn("tool_call", event_names)

        tool_call = json.loads(events[event_names.index("tool_call")]["data"])
        self.assertEqual(tool_call["tool_name"], "search_world_entries")
        self.assertEqual(tool_call["arguments"], {"query": "reach"})
        rest_post_mock.assert_not_awaited()

    async def test_requires_messages(self):
        with self.assertRaises(Exception):
            await self._run_tool_stream([], payload={
                "conversation_id": 123,
                "messages": [],
                "tools": [{"type": "function", "function": {"name": "x"}}],
            })
