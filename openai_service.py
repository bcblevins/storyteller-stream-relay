import openai
from typing import Any, List, Dict, Generator, Optional, Union, AsyncGenerator
import json
import logging
from openai import OpenAI, APIError, APIConnectionError, RateLimitError, AuthenticationError, AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam
from request_transforms import normalize_completion_base_url

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _chat_completion_kwargs(
        *,
        model: str,
        messages: List[ChatCompletionMessageParam],
        temperature: float,
        max_tokens: Optional[int],
        **kwargs,
) -> Dict[str, Any]:
    request_kwargs: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        **kwargs,
    }
    if isinstance(max_tokens, int) and max_tokens > 0:
        request_kwargs["max_tokens"] = max_tokens
    return request_kwargs


class OpenAIService:
    _REASONING_DELTA_KEYS = (
        "reasoning_content",
        "reasoning",
        "reasoning_delta",
        "thinking_content",
        "thinking",
        "thinking_delta",
    )
    _TEXT_DELTA_KEYS = ("text", "content", "delta")

    def __init__(self):
        self.client: Optional[AsyncOpenAI] = None
        self.initialized = False

    def _ensure_initialized(self):
        """Ensure the client is initialized before use"""
        if not self.initialized:
            raise ValueError("OpenAI client not initialized. Call initialize_with_config() first.")

    def _log_error_with_context(self, method_name: str, error: Exception, bot_config: Optional[Dict] = None):
        """
        Enhanced error logging with method name and bot configuration context

        Args:
            method_name: Name of the method where the error occurred
            error: The exception that was raised
            bot_config: Bot configuration dictionary (optional)
        """
        # Sanitize bot config for logging (remove sensitive data)
        sanitized_config = {}
        if bot_config:
            sanitized_config = {
                'model': bot_config.get('model'),
                'base_url': bot_config.get('access_path'),
                'temperature': bot_config.get('temperature'),
                'max_tokens': bot_config.get('max_tokens'),
                'context_size': bot_config.get('context_size')
            }

        logger.error(
            f"OpenAI Service Error - Method: {method_name}, "
            f"Error: {type(error).__name__}: {str(error)}, "
            "Bot Config:\n"
            f"'model': {sanitized_config.get('model')},\n"
            f"'base_url': {sanitized_config.get('access_path')},\n"
            f"'temperature': {sanitized_config.get('temperature')},\n"
            f"'max_tokens': {sanitized_config.get('max_tokens')},\n"
            f"'context_size': {sanitized_config.get('context_size')}\n"
        )

    async def initialize_with_config(
        self, api_key: str, base_url: Optional[str] = None, *, max_retries: Optional[int] = None,
    ):
        """Initialize client with specific configuration"""
        try:
            normalized_base_url = normalize_completion_base_url(base_url)
            self.client = AsyncOpenAI(
                api_key=api_key,
                base_url=normalized_base_url if normalized_base_url else "https://api.deepseek.com/v1",
                **({"max_retries": max_retries} if max_retries is not None else {}),
            )
            self.initialized = True
            logger.info(
                "OpenAI client initialized with config:\n"
                f"base_url: {normalized_base_url}"
            )
        except Exception as e:
            logger.error(f"Failed to initialize OpenAI client with custom config: {e}")
            raise

    async def create_chat_completion_stream(
            self,
            messages: List[ChatCompletionMessageParam],
            model: str = "deepseek-chat",
            temperature: float = 0.7,
            max_tokens: Optional[int] = 1000,
            bot_config: Optional[Dict] = None,
            **kwargs
    ) -> AsyncGenerator[Dict, None]:
        """
        Create a streaming chat completion using OpenAI API

        Args:
            messages: List of message objects with role and content
            model: Model name to use
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            bot_config: Bot configuration dictionary for error context (optional)
            **kwargs: Additional parameters for the API call

        Yields:
            Dictionary with content chunks or error information
        """
        self._ensure_initialized()
        try:
            async with self.client.chat.completions.stream(**_chat_completion_kwargs(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs
            )) as stream:
                async for event in stream:
                    et = getattr(event, "type", None)
                    # The SDK exposes finish codes on the raw chunk, separate
                    # from content.delta. Never emit the chunk itself.
                    choices = getattr(getattr(event, "chunk", event), "choices", None)
                    if choices:
                        codes = {}
                        for field in ("finish_reason", "native_finish_reason"):
                            code = getattr(choices[0], field, None)
                            if isinstance(code, str) and code.strip():
                                codes[field] = code.strip()
                        if codes:
                            yield codes

                    reasoning = self._extract_reasoning_delta(event)
                    if reasoning:
                        yield {"reasoning": reasoning, "error": None}

                    # --- Modern event API ---
                    if et == "content.delta":
                        text = getattr(event, "delta", None)
                        if text:
                            yield {"content": text, "error": None}
                        continue

                    if et == "message.stop":
                        break

                    # --- Legacy OpenAI 0.x path (rare now) ---
                    if getattr(event, "choices", None):
                        delta = event.choices[0].delta
                        if getattr(delta, "content", None):
                            yield {"content": delta.content, "error": None}
                        continue
                    



        except RateLimitError as e:
            yield {"content": None, "error": f"Rate limit exceeded: {e}"}
        except AuthenticationError as e:
            yield {"content": None, "error": f"Authentication failed: {e}"}
        except (APIConnectionError, APIError) as e:
            yield {"content": None, "error": f"API error: {e}"}
        except Exception as e:
            yield {"content": None, "error": f"Unexpected error: {e}"}

    async def create_chat_completion_tool_stream(
            self,
            messages: List[ChatCompletionMessageParam],
            model: str = "deepseek-chat",
            temperature: float = 0.7,
            max_tokens: Optional[int] = 1000,
            bot_config: Optional[Dict] = None,
            tools: Optional[List[Dict[str, Any]]] = None,
            tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
            parallel_tool_calls: Optional[bool] = None,
            **kwargs
    ) -> AsyncGenerator[Dict, None]:
        """
        Stream a chat completion that may include tool calls.
        """
        self._ensure_initialized()
        stream = None
        try:
            stream = await self.client.chat.completions.create(**_chat_completion_kwargs(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **({"tools": tools} if tools else {}),
                **({"tool_choice": tool_choice} if tool_choice is not None else {}),
                **({"parallel_tool_calls": parallel_tool_calls} if parallel_tool_calls is not None else {}),
                stream=True,
                **kwargs
            ))

            async for chunk in stream:
                tool_call_start = self._extract_tool_call_start(chunk)
                if tool_call_start:
                    yield {"tool_call_start": tool_call_start, "error": None}
                    continue

                usage = self._dump_openai_model(getattr(chunk, "usage", None))
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    if usage:
                        yield {"usage": usage, "error": None}
                    continue

                choice = choices[0]
                # Keep the provider's continuation fields separate from the
                # display-only reasoning string. Nulls inside signed/opaque
                # reasoning details must not be discarded during serialization.
                delta = self._dump_openai_model(getattr(choice, "delta", None), exclude_none=False) or {}
                tool_calls = delta.get("tool_calls") or []
                content = delta.get("content")
                reasoning = self._extract_reasoning_delta(delta)
                finish_reason = getattr(choice, "finish_reason", None)

                payload = {
                    "assistant_delta": delta,
                    "provider_model": getattr(chunk, "model", None),
                    "content": content,
                    "reasoning": reasoning,
                    "tool_calls": tool_calls,
                    "finish_reason": finish_reason,
                    "usage": usage,
                    "error": None,
                }
                if delta or finish_reason or usage:
                    yield payload

        except RateLimitError as e:
            self._log_error_with_context("create_chat_completion_tool_stream", e, bot_config)
            yield {"content": None, "tool_calls": None, "error": f"Rate limit exceeded: {e}"}
        except AuthenticationError as e:
            self._log_error_with_context("create_chat_completion_tool_stream", e, bot_config)
            yield {"content": None, "tool_calls": None, "error": f"Authentication failed: {e}"}
        except APIConnectionError as e:
            self._log_error_with_context("create_chat_completion_tool_stream", e, bot_config)
            yield {"content": None, "tool_calls": None, "error": f"Connection error: {e}"}
        except APIError as e:
            self._log_error_with_context("create_chat_completion_tool_stream", e, bot_config)
            yield {"content": None, "tool_calls": None, "error": f"API error: {e}"}
        except Exception as e:
            self._log_error_with_context("create_chat_completion_tool_stream", e, bot_config)
            yield {"content": None, "tool_calls": None, "error": f"Unexpected error: {e}"}
        finally:
            if stream is not None and callable(getattr(stream, "close", None)):
                await stream.close()

    def _extract_tool_call_start(self, value: Any) -> Optional[Dict[str, Any]]:
        event_type = value.get("type") if isinstance(value, dict) else getattr(value, "type", None)
        if event_type != "content_block_start":
            return None

        content_block = value.get("content_block") if isinstance(value, dict) else getattr(value, "content_block", None)
        content_block = self._dump_openai_model(content_block) or {}
        if not isinstance(content_block, dict) or content_block.get("type") != "tool_use":
            return None

        name = content_block.get("name")
        return {"tool_name": name if isinstance(name, str) and name else None}

    def _dump_openai_model(self, value: Any, *, exclude_none: bool = True) -> Any:
        if value is None:
            return None
        if isinstance(value, dict):
            return value
        if isinstance(value, list):
            return [self._dump_openai_model(item, exclude_none=exclude_none) for item in value]
        if hasattr(value, "model_dump"):
            return value.model_dump(exclude_none=exclude_none)
        return value

    def _extract_reasoning_delta(self, value: Any) -> Optional[str]:
        if value is None:
            return None

        chunk = getattr(value, "chunk", None)
        if chunk is not None:
            text = self._extract_reasoning_delta(chunk)
            if text:
                return text

        choices = None
        if isinstance(value, dict):
            choices = value.get("choices")
        else:
            choices = getattr(value, "choices", None)
        if choices:
            parts = []
            for choice in choices:
                delta = choice.get("delta") if isinstance(choice, dict) else getattr(choice, "delta", None)
                text = self._extract_reasoning_delta(delta)
                if text:
                    parts.append(text)
            if parts:
                return "".join(parts)

        for key in self._REASONING_DELTA_KEYS:
            raw = value.get(key) if isinstance(value, dict) else getattr(value, key, None)
            text = self._coerce_reasoning_text(raw)
            if text:
                return text

        return None

    def _coerce_reasoning_text(self, value: Any) -> Optional[str]:
        if not value or isinstance(value, bool):
            return None
        if isinstance(value, str):
            return value
        if isinstance(value, dict):
            for key in self._TEXT_DELTA_KEYS:
                text = self._coerce_reasoning_text(value.get(key))
                if text:
                    return text
            return None
        if isinstance(value, list):
            parts = [text for item in value if (text := self._coerce_reasoning_text(item))]
            return "".join(parts) if parts else None
        return None

    async def create_chat_completion_response(
            self,
            messages: List[ChatCompletionMessageParam],
            model: str = "deepseek-chat",
            temperature: float = 0.7,
            max_tokens: Optional[int] = 1000,
            bot_config: Optional[Dict] = None,
            **kwargs
    ) -> Dict[str, Any]:
        """
        Create a non-streaming async chat completion and normalize the response.
        """
        self._ensure_initialized()

        try:
            response = await self.client.chat.completions.create(**_chat_completion_kwargs(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=False,
                **kwargs
            ))

            choice = response.choices[0] if response.choices else None
            message = choice.message.model_dump(exclude_none=True) if choice and choice.message else None
            usage = response.usage.model_dump(exclude_none=True) if response.usage else None

            return {
                "message": message,
                "finish_reason": choice.finish_reason if choice else None,
                "usage": usage,
                "error": None,
            }

        except RateLimitError as e:
            self._log_error_with_context("create_chat_completion_response", e, bot_config)
            return {"message": None, "finish_reason": None, "usage": None, "error": f"Rate limit exceeded: {e}"}
        except AuthenticationError as e:
            self._log_error_with_context("create_chat_completion_response", e, bot_config)
            return {"message": None, "finish_reason": None, "usage": None, "error": f"Authentication failed: {e}"}
        except APIConnectionError as e:
            self._log_error_with_context("create_chat_completion_response", e, bot_config)
            return {"message": None, "finish_reason": None, "usage": None, "error": f"Connection error: {e}"}
        except APIError as e:
            self._log_error_with_context("create_chat_completion_response", e, bot_config)
            return {"message": None, "finish_reason": None, "usage": None, "error": f"API error: {e}"}
        except Exception as e:
            self._log_error_with_context("create_chat_completion_response", e, bot_config)
            return {"message": None, "finish_reason": None, "usage": None, "error": f"Unexpected error: {e}"}

    def create_chat_completion(
            self,
            messages: List[ChatCompletionMessageParam],
            model: str = "deepseek-chat",
            temperature: float = 0.7,
            max_tokens: Optional[int] = 1000,
            bot_config: Optional[Dict] = None,
            **kwargs
    ) -> Dict:
        """
        Create a non-streaming chat completion

        Args:
            messages: List of message objects with role and content
            model: Model name to use
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            bot_config: Bot configuration dictionary for error context (optional)
            **kwargs: Additional parameters for the API call

        Returns:
            Dictionary with the completion response
        """
        self._ensure_initialized()

        try:
            response = self.client.chat.completions.create(**_chat_completion_kwargs(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=False,
                **kwargs
            ))

            return {
                "content": response.choices[0].message.content,
                "error": None,
                "usage": response.usage.dict() if response.usage else None
            }

        except RateLimitError as e:
            self._log_error_with_context("create_chat_completion", e, bot_config)
            return {
                "content": None,
                "error": f"Rate limit exceeded. Please try again later. {e}"
            }
        except AuthenticationError as e:
            self._log_error_with_context("create_chat_completion", e, bot_config)
            return {
                "content": None,
                "error": f"Authentication failed. Please check your API key. {e}"
            }
        except APIConnectionError as e:
            self._log_error_with_context("create_chat_completion", e, bot_config)
            return {
                "content": None,
                "error": f"Connection error. Please check your network connection. {e}"
            }
        except APIError as e:
            self._log_error_with_context("create_chat_completion", e, bot_config)
            return {
                "content": None,
                "error": f"API error: {e}"
            }
        except Exception as e:
            self._log_error_with_context("create_chat_completion", e, bot_config)
            return {
                "content": None,
                "error": f"Unexpected error: {e}"
            }

    def validate_api_key(self, api_key: str, base_url: Optional[str] = None) -> bool:
        """
        Validate an API key by making a simple test request

        Args:
            api_key: API key to validate
            base_url: Base URL for the API (optional)

        Returns:
            True if valid, False otherwise
        """
        try:
            normalized_base_url = normalize_completion_base_url(base_url)
            test_client = OpenAI(
                api_key=api_key,
                base_url=normalized_base_url if normalized_base_url else "https://api.deepseek.com/v1"
            )

            # Make a minimal test request
            test_client.chat.completions.create(
                model="deepseek-chat",
                messages=[{"role": "user", "content": "Hello"}],
                max_tokens=1
            )

            return True
        except Exception as e:
            # Create a minimal bot config for error context
            bot_config = {
                'model': 'deepseek-chat',
                'access_path': normalized_base_url if normalized_base_url else "https://api.deepseek.com/v1"
            }
            self._log_error_with_context("validate_api_key", e, bot_config)
            return False


# Global instance for easy access
openai_service = OpenAIService()#
