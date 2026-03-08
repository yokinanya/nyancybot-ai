from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from nonebot import logger
from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    RateLimitError,
)

from .config import Config, ConfigManager, OpenAIModelConfig, OpenAIProviderConfig
from .repository import ChatEventContext, ChatStorePayload, ChatUsage, save_chat_record


class OpenAIConfigError(RuntimeError):
    pass


class OpenAIRequestError(RuntimeError):
    pass


@dataclass(slots=True)
class ChatMessage:
    role: str
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(slots=True)
class ChatResult:
    reply_text: str
    provider_alias: str
    model_alias: str
    model_name: str
    usage: ChatUsage


class SessionStore:
    def __init__(self, max_history_pairs: int) -> None:
        self.max_history_pairs = max_history_pairs
        self._sessions: dict[str, deque[ChatMessage]] = defaultdict(
            lambda: deque(maxlen=max_history_pairs * 2)
        )

    def get_messages(self, session_id: str) -> list[ChatMessage]:
        return list(self._sessions[session_id])

    def append_round(self, session_id: str, user_message: str, assistant_message: str) -> None:
        if self.max_history_pairs <= 0:
            return
        messages = self._sessions[session_id]
        messages.append(ChatMessage(role="user", content=user_message))
        messages.append(ChatMessage(role="assistant", content=assistant_message))
        logger.debug(f"OpenAI QQ Chat 已写入会话历史: session_id={session_id}, total_messages={len(messages)}")

    def clear(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
        logger.info(f"OpenAI QQ Chat 已清空会话: session_id={session_id}")


class OpenAIChatService:
    def __init__(self, config_manager: ConfigManager) -> None:
        self.config_manager = config_manager
        config = config_manager.get_config()
        self.sessions = SessionStore(config.openai_max_history_pairs)

    async def chat(self, context: ChatEventContext, user_input: str, image_data_urls: list[str]) -> ChatResult:
        config = self.config_manager.get_config()
        active_model_alias = self.config_manager.get_active_model_alias()
        active_model = self.config_manager.get_active_model_config()
        provider_alias = active_model.provider
        provider_config = self.config_manager.get_provider_config(provider_alias)
        if not provider_config.api_key:
            raise OpenAIConfigError(f"Provider {provider_alias} 的 API Key 未配置")

        client = self._build_client(provider_config, config.openai_timeout)
        history = self.sessions.get_messages(context.session_id)
        payload = self._build_payload(config, history, user_input, image_data_urls, provider_config, active_model)
        request_options = self._build_request_options(provider_config, active_model)

        accepted_images = len(image_data_urls) if active_model.multimodal else 0
        if image_data_urls and not active_model.multimodal:
            logger.info(
                f"OpenAI QQ Chat 当前模型不支持多模态，已忽略图片: "
                f"session_id={context.session_id}, model_alias={active_model_alias}, image_count={len(image_data_urls)}"
            )

        logger.info(
            f"OpenAI QQ Chat 开始请求: session_id={context.session_id}, user_id={context.user_id}, "
            f"event_type={context.event_type}, provider_alias={provider_alias}, "
            f"model_alias={active_model_alias}, model={active_model.model}, api_mode={active_model.api_mode}, "
            f"history_messages={len(history)}, input_length={len(user_input)}, image_count={accepted_images}, "
            f"reasoning_effort={active_model.reasoning_effort or 'default'}, "
            f"token_limit_param={self._resolve_token_limit_param(provider_config, active_model)}"
        )

        try:
            completion = await self._create_completion(client, payload, request_options, active_model)
        except AuthenticationError as exc:
            logger.warning(f"OpenAI QQ Chat 认证失败: session_id={context.session_id}, detail={exc}")
            await self._save_error_record(
                context=context,
                provider_alias=provider_alias,
                model_alias=active_model_alias,
                model_name=active_model.model,
                user_input=user_input,
                image_count=accepted_images,
                error_message="认证失败，请检查 API Key。",
            )
            raise OpenAIRequestError("认证失败，请检查 API Key。") from exc
        except RateLimitError as exc:
            logger.warning(f"OpenAI QQ Chat 命中限流: session_id={context.session_id}, detail={exc}")
            await self._save_error_record(
                context=context,
                provider_alias=provider_alias,
                model_alias=active_model_alias,
                model_name=active_model.model,
                user_input=user_input,
                image_count=accepted_images,
                error_message="请求过于频繁，请稍后再试。",
            )
            raise OpenAIRequestError("请求过于频繁，请稍后再试。") from exc
        except APITimeoutError as exc:
            logger.warning(f"OpenAI QQ Chat 请求超时: session_id={context.session_id}, detail={exc}")
            await self._save_error_record(
                context=context,
                provider_alias=provider_alias,
                model_alias=active_model_alias,
                model_name=active_model.model,
                user_input=user_input,
                image_count=accepted_images,
                error_message="请求超时，请稍后再试。",
            )
            raise OpenAIRequestError("请求超时，请稍后再试。") from exc
        except APIConnectionError as exc:
            logger.warning(f"OpenAI QQ Chat 网络连接失败: session_id={context.session_id}, detail={exc}")
            await self._save_error_record(
                context=context,
                provider_alias=provider_alias,
                model_alias=active_model_alias,
                model_name=active_model.model,
                user_input=user_input,
                image_count=accepted_images,
                error_message="无法连接到 OpenAI 服务。",
            )
            raise OpenAIRequestError("无法连接到 OpenAI 服务。") from exc
        except APIStatusError as exc:
            logger.warning(
                f"OpenAI QQ Chat 接口返回错误: session_id={context.session_id}, "
                f"status_code={exc.status_code}, detail={exc}"
            )
            await self._save_error_record(
                context=context,
                provider_alias=provider_alias,
                model_alias=active_model_alias,
                model_name=active_model.model,
                user_input=user_input,
                image_count=accepted_images,
                error_message=f"HTTP {exc.status_code}: OpenAI 接口请求失败",
            )
            raise OpenAIRequestError(f"HTTP {exc.status_code}: OpenAI 接口请求失败") from exc
        except APIError as exc:
            logger.warning(f"OpenAI QQ Chat SDK 错误: session_id={context.session_id}, detail={exc}")
            await self._save_error_record(
                context=context,
                provider_alias=provider_alias,
                model_alias=active_model_alias,
                model_name=active_model.model,
                user_input=user_input,
                image_count=accepted_images,
                error_message="OpenAI 服务返回异常。",
            )
            raise OpenAIRequestError("OpenAI 服务返回异常。") from exc

        try:
            result = self._build_result(completion, provider_alias, active_model_alias, active_model.api_mode)
        except OpenAIRequestError as exc:
            await self._save_error_record(
                context=context,
                provider_alias=provider_alias,
                model_alias=active_model_alias,
                model_name=active_model.model,
                user_input=user_input,
                image_count=accepted_images,
                error_message=str(exc),
            )
            raise
        logger.info(
            f"OpenAI QQ Chat 请求完成: session_id={context.session_id}, provider_alias={result.provider_alias}, "
            f"model_alias={result.model_alias}, output_length={len(result.reply_text)}, "
            f"total_tokens={result.usage.total_tokens}"
        )
        return result

    def reset(self, session_id: str) -> None:
        self.sessions.clear(session_id)

    def append_round(self, session_id: str, user_message: str, assistant_message: str) -> None:
        self.sessions.append_round(session_id, user_message, assistant_message)

    @staticmethod
    def _serialize_history(messages: Iterable[ChatMessage]) -> list[dict[str, str]]:
        return [message.to_dict() for message in messages]

    @staticmethod
    def _build_payload(
        config: Config,
        history: list[ChatMessage],
        user_input: str,
        image_data_urls: list[str],
        provider_config: OpenAIProviderConfig,
        model_config: OpenAIModelConfig,
    ) -> dict[str, Any]:
        if model_config.api_mode == "responses":
            payload = OpenAIChatService._build_responses_payload(
                config, history, user_input, image_data_urls, model_config
            )
        else:
            payload = OpenAIChatService._build_chat_payload(config, history, user_input, image_data_urls, model_config)
        OpenAIChatService._apply_token_limit(payload, config.openai_max_tokens, provider_config, model_config)
        OpenAIChatService._apply_optional_sampling_params(payload, model_config)
        OpenAIChatService._drop_disabled_params(payload, provider_config, model_config)
        return payload

    @staticmethod
    def _build_chat_payload(
        config: Config,
        history: list[ChatMessage],
        user_input: str,
        image_data_urls: list[str],
        model_config: OpenAIModelConfig,
    ) -> dict[str, Any]:
        payload = {
            "model": model_config.model,
            "messages": [
                {"role": "system", "content": config.openai_system_prompt},
                *OpenAIChatService._serialize_history(history),
                {
                    "role": "user",
                    "content": OpenAIChatService._build_user_content(user_input, image_data_urls, model_config),
                },
            ],
        }
        if model_config.reasoning_effort is not None:
            payload["reasoning_effort"] = model_config.reasoning_effort
        return payload

    @staticmethod
    def _build_responses_payload(
        config: Config,
        history: list[ChatMessage],
        user_input: str,
        image_data_urls: list[str],
        model_config: OpenAIModelConfig,
    ) -> dict[str, Any]:
        input_items: list[dict[str, Any]] = []
        for message in history:
            input_items.append({"role": message.role, "content": message.content})
        input_items.append(
            {
                "role": "user",
                "content": OpenAIChatService._build_responses_user_content(user_input, image_data_urls, model_config),
            }
        )

        payload = {
            "model": model_config.model,
            "instructions": config.openai_system_prompt,
            "input": input_items,
        }
        if model_config.reasoning_effort is not None:
            payload["reasoning"] = {"effort": model_config.reasoning_effort}
        return payload

    @staticmethod
    def _apply_optional_sampling_params(payload: dict[str, Any], model_config: OpenAIModelConfig) -> None:
        if model_config.temperature is not None:
            payload["temperature"] = model_config.temperature
        if model_config.top_p is not None:
            payload["top_p"] = model_config.top_p

    @staticmethod
    async def _create_completion(
        client: AsyncOpenAI,
        payload: dict[str, Any],
        request_options: dict[str, Any],
        model_config: OpenAIModelConfig,
    ) -> object:
        if model_config.api_mode == "responses":
            return await client.responses.create(**payload, **request_options)
        return await client.chat.completions.create(**payload, **request_options)

    @staticmethod
    def _build_result(completion: object, provider_alias: str, model_alias: str, api_mode: str) -> ChatResult:
        if api_mode == "responses":
            return OpenAIChatService._build_responses_result(completion, provider_alias, model_alias)
        return OpenAIChatService._build_chat_result(completion, provider_alias, model_alias)

    @staticmethod
    def _build_chat_result(completion: object, provider_alias: str, model_alias: str) -> ChatResult:
        choices = getattr(completion, "choices", None)
        if not isinstance(choices, list) or not choices:
            raise OpenAIRequestError("OpenAI 响应缺少 choices")

        message = getattr(choices[0], "message", None)
        if message is None:
            raise OpenAIRequestError("OpenAI 响应缺少 message")

        content = getattr(message, "content", None)
        reply_text = OpenAIChatService._extract_text_content(content)
        if reply_text:
            usage = getattr(completion, "usage", None)
            return ChatResult(
                reply_text=reply_text,
                provider_alias=provider_alias,
                model_alias=model_alias,
                model_name=getattr(completion, "model", "") or "unknown",
                usage=ChatUsage(
                    prompt_tokens=getattr(usage, "prompt_tokens", None),
                    completion_tokens=getattr(usage, "completion_tokens", None),
                    total_tokens=getattr(usage, "total_tokens", None),
                ),
            )

        raise OpenAIRequestError("OpenAI 响应里没有可用文本")

    @staticmethod
    def _build_responses_result(completion: object, provider_alias: str, model_alias: str) -> ChatResult:
        reply_text = OpenAIChatService._extract_responses_text_content(completion)
        if not reply_text:
            raise OpenAIRequestError("Responses 响应里没有可用文本")

        usage = getattr(completion, "usage", None)
        return ChatResult(
            reply_text=reply_text,
            provider_alias=provider_alias,
            model_alias=model_alias,
            model_name=getattr(completion, "model", "") or "unknown",
            usage=ChatUsage(
                prompt_tokens=getattr(usage, "input_tokens", None),
                completion_tokens=getattr(usage, "output_tokens", None),
                total_tokens=getattr(usage, "total_tokens", None),
            ),
        )

    async def _save_error_record(
        self,
        context: ChatEventContext,
        provider_alias: str,
        model_alias: str,
        model_name: str,
        user_input: str,
        image_count: int,
        error_message: str,
    ) -> None:
        await save_chat_record(
            ChatStorePayload(
                context=context,
                provider_alias=provider_alias,
                model_alias=model_alias,
                model_name=model_name,
                prompt_text=user_input,
                reply_text=None,
                status="error",
                image_count=image_count,
                error_message=error_message,
            )
        )

    @staticmethod
    def _build_client(provider_config: OpenAIProviderConfig, default_timeout: float) -> AsyncOpenAI:
        return AsyncOpenAI(
            api_key=provider_config.api_key or None,
            base_url=provider_config.base_url,
            timeout=provider_config.timeout or default_timeout,
            default_headers=provider_config.extra_headers or None,
            default_query=provider_config.extra_query or None,
        )

    @staticmethod
    def _resolve_token_limit_param(
        provider_config: OpenAIProviderConfig,
        model_config: OpenAIModelConfig,
    ) -> str | None:
        token_limit_param = model_config.token_limit_param or provider_config.token_limit_param
        if token_limit_param == "none":
            return None
        return token_limit_param

    @classmethod
    def _apply_token_limit(
        cls,
        payload: dict[str, Any],
        default_token_limit: int | None,
        provider_config: OpenAIProviderConfig,
        model_config: OpenAIModelConfig,
    ) -> None:
        token_limit = model_config.token_limit
        if token_limit is None:
            token_limit = default_token_limit
        token_limit_param = cls._resolve_token_limit_param(provider_config, model_config)
        if token_limit is None or token_limit_param is None:
            return
        payload[token_limit_param] = token_limit

    @staticmethod
    def _drop_disabled_params(
        payload: dict[str, Any],
        provider_config: OpenAIProviderConfig,
        model_config: OpenAIModelConfig,
    ) -> None:
        disabled_params = {
            *provider_config.disabled_request_params,
            *model_config.disabled_request_params,
        }
        for param_name in disabled_params:
            payload.pop(param_name, None)

    @staticmethod
    def _build_request_options(
        provider_config: OpenAIProviderConfig,
        model_config: OpenAIModelConfig,
    ) -> dict[str, Any]:
        request_options: dict[str, Any] = {}
        extra_headers = {**provider_config.extra_headers, **model_config.extra_headers}
        extra_query = {**provider_config.extra_query, **model_config.extra_query}
        extra_body = {**provider_config.extra_body, **model_config.extra_body}

        if extra_headers:
            request_options["extra_headers"] = extra_headers
        if extra_query:
            request_options["extra_query"] = extra_query
        if extra_body:
            request_options["extra_body"] = extra_body
        return request_options

    @staticmethod
    def _build_responses_user_content(
        user_input: str,
        image_data_urls: list[str],
        model_config: OpenAIModelConfig,
    ) -> str | list[dict[str, Any]]:
        if not model_config.multimodal or not image_data_urls:
            return user_input

        content: list[dict[str, Any]] = []
        if user_input:
            content.append({"type": "input_text", "text": user_input})
        for data_url in image_data_urls:
            content.append({"type": "input_image", "image_url": data_url, "detail": "auto"})
        return content

    @staticmethod
    def _build_user_content(
        user_input: str,
        image_data_urls: list[str],
        model_config: OpenAIModelConfig,
    ) -> str | list[dict[str, Any]]:
        if not model_config.multimodal or not image_data_urls:
            return user_input

        content: list[dict[str, Any]] = []
        if user_input:
            content.append({"type": "text", "text": user_input})
        for data_url in image_data_urls:
            content.append({"type": "image_url", "image_url": {"url": data_url}})
        return content

    @staticmethod
    def _extract_responses_text_content(content: object) -> str:
        output = getattr(content, "output", None)
        if not isinstance(output, list):
            return ""

        parts: list[str] = []
        for item in output:
            if getattr(item, "type", None) != "message":
                continue
            for piece in getattr(item, "content", []) or []:
                text: str | None
                piece_type = getattr(piece, "type", None)
                if piece_type == "output_text":
                    text = getattr(piece, "text", None)
                elif piece_type == "refusal":
                    text = getattr(piece, "refusal", None)
                else:
                    text = None
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
        return "\n".join(parts).strip()

    @staticmethod
    def _extract_text_content(content: object) -> str:
        if isinstance(content, str) and content.strip():
            return content.strip()
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if not isinstance(item, dict):
                    continue
                if item.get("type") != "text":
                    continue
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
            if parts:
                return "\n".join(parts).strip()
        return ""
