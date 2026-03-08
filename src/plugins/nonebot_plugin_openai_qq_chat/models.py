from datetime import UTC, datetime

from nonebot_plugin_orm import Model
from sqlalchemy import DateTime, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column


class ChatRecord(Model):
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(255), index=True)
    user_id: Mapped[str] = mapped_column(String(128), index=True)
    event_type: Mapped[str] = mapped_column(String(64), index=True)
    chat_type: Mapped[str] = mapped_column(String(32), index=True)
    provider_alias: Mapped[str] = mapped_column(String(64), index=True)
    model_alias: Mapped[str] = mapped_column(String(64), index=True)
    model_name: Mapped[str] = mapped_column(String(128))
    prompt_text: Mapped[str] = mapped_column(Text)
    reply_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(16), index=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    moderation_stage: Mapped[str | None] = mapped_column(String(16), nullable=True, index=True)
    moderation_action: Mapped[str | None] = mapped_column(String(16), nullable=True, index=True)
    moderation_provider: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    moderation_category: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    moderation_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    prompt_length: Mapped[int] = mapped_column(Integer, default=0)
    reply_length: Mapped[int] = mapped_column(Integer, default=0)
    image_count: Mapped[int] = mapped_column(Integer, default=0)
    prompt_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    completion_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    group_openid: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    guild_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    channel_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        index=True,
    )
