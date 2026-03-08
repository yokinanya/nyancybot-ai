import base64

import aiohttp
from nonebot import get_plugin_config, logger, on_message, require
from nonebot.adapters import Event
from nonebot.adapters.qq import Bot, MessageSegment
from nonebot.adapters.qq.event import (
    AtMessageCreateEvent,
    C2CMessageCreateEvent,
    DirectMessageCreateEvent,
    GroupAtMessageCreateEvent,
    MessageEvent,
)
from nonebot.plugin import PluginMetadata
from nonebot.rule import Rule

ORM_PLUGIN = require("nonebot_plugin_orm")
from .config import Config, ConfigManager, build_config_manager  # noqa: E402
from .models import ChatRecord  # noqa: E402
from .moderation import ModerationDecision, ModerationService  # noqa: E402
from .repository import ChatEventContext, ChatStorePayload, save_chat_record  # noqa: E402
from .service import ChatResult, OpenAIChatService, OpenAIConfigError, OpenAIRequestError  # noqa: E402

REGISTERED_MODELS = (ChatRecord,)

__plugin_meta__ = PluginMetadata(
    name="OpenAI QQ Chat",
    description="基于 nonebot.adapters.qq 的简易 OpenAI 聊天插件",
    usage=(
        "私聊机器人，或在群/频道里 @ 机器人后直接说话。"
        "发送 /reset 或 /重置 可清空当前会话。"
        "通用命令：/当前模型。"
    ),
    config=Config,
)

config_manager = build_config_manager(get_plugin_config(Config))
service = OpenAIChatService(config_manager)
moderation_service = ModerationService(config_manager)

SUPPORTED_EVENTS = (
    AtMessageCreateEvent,
    C2CMessageCreateEvent,
    DirectMessageCreateEvent,
    GroupAtMessageCreateEvent,
)
RESET_COMMANDS = {"/reset", "/重置"}
RESET_COMMANDS_CASEFOLD = {item.casefold() for item in RESET_COMMANDS}
CURRENT_MODEL_COMMANDS = {"/当前模型", "/currentmodel"}


def _is_supported_event(event: Event) -> bool:
    return isinstance(event, SUPPORTED_EVENTS)


def _normalize_text(event: MessageEvent) -> str:
    return event.get_message().extract_plain_text().strip()


def _extract_image_urls(event: MessageEvent) -> list[str]:
    image_urls: list[str] = []
    for segment in event.get_message():
        if segment.type != "image":
            continue
        url = segment.data.get("url")
        if isinstance(url, str) and url:
            image_urls.append(url)
    return image_urls


async def _download_image_as_data_url(url: str) -> str:
    timeout = aiohttp.ClientTimeout(total=30)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(url) as response:
            if response.status >= 400:
                raise OpenAIRequestError(f"下载图片失败: HTTP {response.status}")
            content = await response.read()
            content_type = response.headers.get("Content-Type", "image/jpeg").split(";", maxsplit=1)[0].strip()

    encoded = base64.b64encode(content).decode("ascii")
    return f"data:{content_type};base64,{encoded}"


async def _prepare_multimodal_images(context: ChatEventContext, image_urls: list[str]) -> list[str]:
    if not image_urls:
        return []

    logger.info(
        f"OpenAI QQ Chat 开始下载图片: session_id={context.session_id}, image_count={len(image_urls)}"
    )
    data_urls: list[str] = []
    for url in image_urls:
        try:
            data_url = await _download_image_as_data_url(url)
        except Exception as exc:
            logger.warning(
                f"OpenAI QQ Chat 下载图片失败: session_id={context.session_id}, url={url}, detail={exc}"
            )
            continue
        data_urls.append(data_url)

    logger.info(
        f"OpenAI QQ Chat 图片下载完成: session_id={context.session_id}, success_count={len(data_urls)}"
    )
    return data_urls


def _is_reset_command(text: str) -> bool:
    return text.strip().casefold() in RESET_COMMANDS_CASEFOLD


def _format_current_model(manager: ConfigManager) -> str:
    # alias = manager.get_active_model_alias()
    model_config = manager.get_active_model_config()
    multimodal = "支持多模态" if model_config.multimodal else "仅文本"
    api_mode = "responses" if model_config.api_mode == "responses" else "chat"
    return f"当前模型：{model_config.model} [{model_config.provider}/{api_mode}]（{multimodal}）"


def _build_context(event: MessageEvent) -> ChatEventContext:
    event_type = type(event).__name__
    if isinstance(event, C2CMessageCreateEvent):
        chat_type = "c2c"
    elif isinstance(event, GroupAtMessageCreateEvent):
        chat_type = "group_at"
    elif isinstance(event, DirectMessageCreateEvent):
        chat_type = "direct"
    elif isinstance(event, AtMessageCreateEvent):
        chat_type = "channel_at"
    else:
        chat_type = "unknown"

    return ChatEventContext(
        session_id=event.get_session_id(),
        user_id=event.get_user_id(),
        event_type=event_type,
        chat_type=chat_type,
        group_openid=getattr(event, "group_openid", None),
        guild_id=getattr(event, "guild_id", None),
        channel_id=getattr(event, "channel_id", None),
    )


def _get_active_model_snapshot() -> tuple[str, str, str]:
    active_model_alias = config_manager.get_active_model_alias()
    active_model = config_manager.get_active_model_config()
    return active_model.provider, active_model_alias, active_model.model


async def _save_success_record(
    context: ChatEventContext,
    prompt: str,
    image_count: int,
    result: ChatResult,
) -> None:
    await save_chat_record(
        ChatStorePayload(
            context=context,
            provider_alias=result.provider_alias,
            model_alias=result.model_alias,
            model_name=result.model_name,
            prompt_text=prompt,
            reply_text=result.reply_text,
            status="success",
            image_count=image_count,
            usage=result.usage,
        )
    )


async def _save_blocked_record(
    context: ChatEventContext,
    prompt: str,
    image_count: int,
    decision: ModerationDecision,
) -> None:
    provider_alias, model_alias, model_name = _get_active_model_snapshot()
    await save_chat_record(
        ChatStorePayload(
            context=context,
            provider_alias=provider_alias,
            model_alias=model_alias,
            model_name=model_name,
            prompt_text=prompt,
            reply_text=decision.block_message,
            status="blocked_input" if decision.stage == "input" else "blocked_output",
            image_count=image_count,
            moderation_stage=decision.stage,
            moderation_action=decision.action,
            moderation_provider=decision.provider,
            moderation_category=decision.category,
            moderation_reason=decision.reason,
        )
    )


chat_matcher = on_message(rule=Rule(_is_supported_event), priority=10, block=True)


@chat_matcher.handle()
async def handle_openai_chat(bot: Bot, event: MessageEvent) -> None:
    context = _build_context(event)
    text = _normalize_text(event)
    image_urls = _extract_image_urls(event)
    logger.info(
        f"OpenAI QQ Chat 收到消息: session_id={context.session_id}, user_id={context.user_id}, "
        f"event_type={context.event_type}, text_length={len(text)}, image_count={len(image_urls)}"
    )

    if text.strip().casefold() in {item.casefold() for item in CURRENT_MODEL_COMMANDS}:
        await chat_matcher.finish(_format_current_model(config_manager))

    if _is_reset_command(text):
        service.reset(context.session_id)
        await chat_matcher.finish("当前会话已重置。")

    prompt = text
    active_model = config_manager.get_active_model_config()
    if not prompt and not image_urls:
        await chat_matcher.finish("请输入想说的话，或发送图片。")
    if not prompt and image_urls and not active_model.multimodal:
        await chat_matcher.finish("当前模型不支持图片输入，请附带文字或联系管理员调整配置。")

    if image_urls and moderation_service.image_should_block():
        decision = ModerationDecision(
            action="block",
            stage="input",
            provider="local",
            category="other",
            reason="image_policy_block",
            hit_type="policy",
            block_message=config_manager.get_moderation_config().block_message_input,
        )
        await _save_blocked_record(context, prompt, len(image_urls), decision)
        await chat_matcher.finish(decision.block_message)

    if prompt:
        input_decision = await moderation_service.moderate_input(context, prompt)
        if input_decision.blocked:
            await _save_blocked_record(context, prompt, len(image_urls), input_decision)
            await chat_matcher.finish(input_decision.block_message)

    image_data_urls: list[str] = []
    if image_urls and active_model.multimodal:
        image_data_urls = await _prepare_multimodal_images(context, image_urls)
        if not image_data_urls:
            await chat_matcher.finish("图片下载失败，暂时无法处理这张图片。")

    try:
        result = await service.chat(context, prompt, image_data_urls)
    except OpenAIConfigError as exc:
        logger.warning(f"OpenAI QQ Chat 配置错误: session_id={context.session_id}, detail={exc}")
        await chat_matcher.finish("OpenAI 配置不完整，请检查 providers.<别名>.api_key。")
    except OpenAIRequestError as exc:
        logger.warning(f"OpenAI QQ Chat 请求失败: session_id={context.session_id}, detail={exc}")
        await chat_matcher.finish(f"请求 AI 失败：{exc}")
    except Exception as exc:  # pragma: no cover - 防止异常直接冒泡打断机器人
        logger.exception(f"OpenAI QQ Chat 未知异常: session_id={context.session_id}, detail={exc}")
        await chat_matcher.finish("AI 服务暂时不可用，请稍后再试。")

    output_decision = await moderation_service.moderate_output(context, result.reply_text, prompt=prompt)
    if output_decision.blocked:
        await _save_blocked_record(context, prompt, len(image_data_urls), output_decision)
        await chat_matcher.finish(output_decision.block_message)

    service.append_round(context.session_id, prompt, result.reply_text)
    await _save_success_record(context, prompt, len(image_data_urls), result)
    await bot.send(event, MessageSegment.text(result.reply_text))
    logger.info(
        f"OpenAI QQ Chat 已发送回复: session_id={context.session_id}, model_alias={result.model_alias}, "
        f"reply_length={len(result.reply_text)}, total_tokens={result.usage.total_tokens}"
    )
