from dataclasses import dataclass

from nonebot import logger
from nonebot_plugin_orm import get_session

from .models import ChatRecord


@dataclass(slots=True)
class ChatEventContext:
    session_id: str
    user_id: str
    event_type: str
    chat_type: str
    group_openid: str | None = None
    guild_id: str | None = None
    channel_id: str | None = None


@dataclass(slots=True)
class ChatUsage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(slots=True)
class ChatStorePayload:
    context: ChatEventContext
    provider_alias: str
    model_alias: str
    model_name: str
    prompt_text: str
    reply_text: str | None
    status: str
    image_count: int = 0
    error_message: str | None = None
    moderation_stage: str | None = None
    moderation_action: str | None = None
    moderation_provider: str | None = None
    moderation_category: str | None = None
    moderation_reason: str | None = None
    usage: ChatUsage | None = None


async def save_chat_record(payload: ChatStorePayload) -> None:
    usage = payload.usage or ChatUsage()
    record = ChatRecord(
        session_id=payload.context.session_id,
        user_id=payload.context.user_id,
        event_type=payload.context.event_type,
        chat_type=payload.context.chat_type,
        provider_alias=payload.provider_alias,
        model_alias=payload.model_alias,
        model_name=payload.model_name,
        prompt_text=payload.prompt_text,
        reply_text=payload.reply_text,
        status=payload.status,
        error_message=payload.error_message,
        moderation_stage=payload.moderation_stage,
        moderation_action=payload.moderation_action,
        moderation_provider=payload.moderation_provider,
        moderation_category=payload.moderation_category,
        moderation_reason=payload.moderation_reason,
        prompt_length=len(payload.prompt_text),
        reply_length=len(payload.reply_text or ""),
        image_count=payload.image_count,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        total_tokens=usage.total_tokens,
        group_openid=payload.context.group_openid,
        guild_id=payload.context.guild_id,
        channel_id=payload.context.channel_id,
    )

    try:
        async with get_session() as session:
            session.add(record)
            await session.flush()
            record_id = record.id
            await session.commit()
    except Exception as exc:  # pragma: no cover - 数据库存储失败不应打断聊天流程
        logger.exception(f"OpenAI QQ Chat 写入数据库失败: {exc}")
        return

    logger.debug(
        f"OpenAI QQ Chat 已写入数据库: session_id={payload.context.session_id}, "
        f"status={payload.status}, record_id={record_id}"
    )
