from __future__ import annotations

from importlib import import_module
from pathlib import Path
from threading import RLock
from typing import Any, Literal

import yaml
from nonebot import logger, require
from pydantic import BaseModel, Field, ValidationError

require("nonebot_plugin_localstore")

localstore = import_module("nonebot_plugin_localstore")

CONFIG_FILE_NAME = "config.yaml"
MODERATION_KEYWORD_FILE_NAME = "moderation_keywords.yaml"
MODERATION_KEYWORD_DIR_NAME = "moderation_keywords"
DEFAULT_BLOCK_MESSAGE_INPUT = "你好，这个问题我暂时无法处理，请稍后再试。"
DEFAULT_BLOCK_MESSAGE_OUTPUT = "当前回复因内容安全策略未返回。"
DEFAULT_MODERATION_KEYWORDS = """
keyword_dir: moderation_keywords
keyword_files: {}
regex_rules: []
whitelist_patterns: []
""".strip()
DEFAULT_MODERATION_TEXT_KEYWORD_FILES: dict[str, str] = {}
APIMode = Literal["chat_completions", "responses"]
TokenLimitParam = Literal["max_tokens", "max_completion_tokens", "max_output_tokens", "none"]


class OpenAIModelConfig(BaseModel):
    provider: str = "default"
    model: str
    multimodal: bool = False
    api_mode: APIMode = "chat_completions"
    reasoning_effort: Literal["minimal", "low", "medium", "high"] | None = None
    token_limit: int | None = Field(default=None, ge=1)
    token_limit_param: TokenLimitParam | None = None
    temperature: float | None = None
    top_p: float | None = None
    extra_headers: dict[str, str] = Field(default_factory=dict)
    extra_query: dict[str, Any] = Field(default_factory=dict)
    extra_body: dict[str, Any] = Field(default_factory=dict)
    disabled_request_params: list[str] = Field(default_factory=list)


class OpenAIProviderConfig(BaseModel):
    api_key: str = ""
    base_url: str = "https://api.openai.com/v1"
    timeout: float | None = Field(default=None, ge=5.0, le=300.0)
    token_limit_param: TokenLimitParam = "max_tokens"
    extra_headers: dict[str, str] = Field(default_factory=dict)
    extra_query: dict[str, Any] = Field(default_factory=dict)
    extra_body: dict[str, Any] = Field(default_factory=dict)
    disabled_request_params: list[str] = Field(default_factory=list)


class ModerationProviderConfig(BaseModel):
    provider: Literal["qwen_guard", "openai_moderation"]
    api_key: str = ""
    base_url: str = "https://api.openai.com/v1"
    model: str = ""
    timeout: float | None = Field(default=None, ge=0.1, le=300.0)


class ModerationConfig(BaseModel):
    enabled: bool = True
    check_input: bool = True
    check_output: bool = True
    local_rules_enabled: bool = True
    remote_enabled: bool = True
    remote_force: bool = True
    remote_provider: str = "qwen_guard"
    remote_timeout: float = Field(default=1.2, ge=0.1, le=30.0)
    block_message_input: str = DEFAULT_BLOCK_MESSAGE_INPUT
    block_message_output: str = DEFAULT_BLOCK_MESSAGE_OUTPUT
    keyword_file: str = MODERATION_KEYWORD_FILE_NAME
    image_policy: Literal["allow", "block"] = "allow"


class Config(BaseModel):
    openai_system_prompt: str = Field(default="你是一个简洁、可靠的 QQ 机器人助手。")
    openai_timeout: float = Field(default=30.0, ge=5.0, le=300.0)
    openai_max_tokens: int | None = Field(default=1024, ge=1)
    openai_max_history_pairs: int = Field(default=5, ge=0, le=20)
    active_model: str = Field(default="default")
    providers: dict[str, OpenAIProviderConfig] = Field(
        default_factory=lambda: {
            "default": OpenAIProviderConfig(
                api_key="",
                base_url="https://api.openai.com/v1",
                timeout=30.0,
            )
        }
    )
    models: dict[str, OpenAIModelConfig] = Field(
        default_factory=lambda: {
            "default": OpenAIModelConfig(
                provider="default",
                model="gpt-4o-mini",
                multimodal=False,
            )
        }
    )
    moderation: ModerationConfig = Field(default_factory=ModerationConfig)
    moderation_providers: dict[str, ModerationProviderConfig] = Field(
        default_factory=lambda: {
            "qwen_guard": ModerationProviderConfig(
                provider="qwen_guard",
                api_key="",
                base_url="https://ai.gitee.com/v1",
                model="Qwen/Qwen3Guard-Gen-0.6B",
                timeout=1.2,
            ),
            "openai_moderation": ModerationProviderConfig(
                provider="openai_moderation",
                api_key="",
                base_url="https://api.openai.com/v1",
                model="omni-moderation-latest",
                timeout=1.2,
            ),
        }
    )


class ConfigManager:
    def __init__(self, config: Config) -> None:
        self._config = config
        self._lock = RLock()
        self._normalize()

    def get_config(self) -> Config:
        with self._lock:
            return self._config

    def get_active_model_alias(self) -> str:
        with self._lock:
            self._normalize()
            return self._config.active_model

    def get_active_model_config(self) -> OpenAIModelConfig:
        with self._lock:
            self._normalize()
            return self._config.models[self._config.active_model]

    def get_provider_config(self, alias: str) -> OpenAIProviderConfig:
        with self._lock:
            self._normalize()
            return self._config.providers[alias]

    def get_moderation_config(self) -> ModerationConfig:
        with self._lock:
            self._normalize()
            return self._config.moderation

    def get_moderation_provider_config(self, alias: str) -> ModerationProviderConfig:
        with self._lock:
            self._normalize()
            return self._config.moderation_providers[alias]

    def _normalize(self) -> None:
        if not self._config.providers:
            self._config.providers = Config().providers
        if not self._config.models:
            self._config.models = Config().models
        for model_config in self._config.models.values():
            if model_config.provider not in self._config.providers:
                model_config.provider = next(iter(self._config.providers))
        if self._config.active_model not in self._config.models:
            self._config.active_model = next(iter(self._config.models))

        if not self._config.moderation_providers:
            self._config.moderation_providers = Config().moderation_providers
        if self._config.moderation.remote_provider not in self._config.moderation_providers:
            self._config.moderation.remote_provider = next(iter(self._config.moderation_providers))


def get_config_file() -> Path:
    return get_config_dir() / CONFIG_FILE_NAME


def get_config_dir() -> Path:
    try:
        return localstore.get_plugin_config_dir()
    except RuntimeError:
        fallback_dir = Path(__file__).resolve().parents[3] / "localstore" / "config" / __package__.split(".")[-1]
        fallback_dir.mkdir(parents=True, exist_ok=True)
        return fallback_dir


def get_moderation_keyword_file(keyword_file: str = MODERATION_KEYWORD_FILE_NAME) -> Path:
    path = Path(keyword_file)
    if path.is_absolute():
        return path
    return get_config_dir() / path
def get_moderation_keyword_dir(keyword_file: str = MODERATION_KEYWORD_FILE_NAME) -> Path:
    rule_file = get_moderation_keyword_file(keyword_file)
    if rule_file.name == MODERATION_KEYWORD_FILE_NAME:
        return rule_file.with_name(MODERATION_KEYWORD_DIR_NAME)
    return rule_file.with_suffix("")


def get_moderation_keyword_text_files(keyword_file: str = MODERATION_KEYWORD_FILE_NAME) -> list[Path]:
    rule_file = get_moderation_keyword_file(keyword_file)
    keyword_files = sorted(path for path in rule_file.parent.glob("*.txt") if path.is_file())
    if keyword_files:
        return keyword_files
    return [rule_file.with_suffix(".txt")]


def ensure_moderation_rule_files(config: Config) -> tuple[Path, list[Path]]:
    keyword_file = get_moderation_keyword_file(config.moderation.keyword_file)
    if not keyword_file.exists():
        keyword_file.write_text(DEFAULT_MODERATION_KEYWORDS + "\n", encoding="utf-8")
        logger.info(f"OpenAI QQ Chat 已初始化内容审查规则文件: {keyword_file}")
    keyword_dir = get_moderation_keyword_dir(config.moderation.keyword_file)
    keyword_dir.mkdir(parents=True, exist_ok=True)
    keyword_text_files = sorted(path for path in keyword_dir.glob("*.txt") if path.is_file())
    if not keyword_text_files:
        for file_name, content in DEFAULT_MODERATION_TEXT_KEYWORD_FILES.items():
            keyword_text_file = keyword_dir / file_name
            keyword_text_file.write_text(content + "\n", encoding="utf-8")
            logger.info(f"OpenAI QQ Chat 已初始化内容审查关键词文件: {keyword_text_file}")
        keyword_text_files = sorted(path for path in keyword_dir.glob("*.txt") if path.is_file())
    return keyword_file, keyword_text_files


def load_config(fallback: Config) -> Config:
    config_file = get_config_file()
    if not config_file.exists():
        save_config(fallback, config_file)
        ensure_moderation_rule_files(fallback)
        logger.info(f"OpenAI QQ Chat 已初始化配置文件: {config_file}")
        return fallback

    try:
        raw_text = config_file.read_text(encoding="utf-8")
        raw_data = yaml.safe_load(raw_text) or {}
    except (OSError, yaml.YAMLError) as exc:
        logger.warning(f"OpenAI QQ Chat 读取 YAML 配置失败，改用环境配置: {exc}")
        ensure_moderation_rule_files(fallback)
        return fallback

    if not isinstance(raw_data, dict):
        logger.warning(f"OpenAI QQ Chat 配置文件格式无效，改用环境配置: {config_file}")
        ensure_moderation_rule_files(fallback)
        return fallback

    merged_data = fallback.model_dump(mode="json", exclude_none=True)
    merged_data.update(raw_data)

    try:
        config = Config.model_validate(merged_data)
    except ValidationError as exc:
        logger.warning(f"OpenAI QQ Chat YAML 配置校验失败，改用环境配置: {exc}")
        ensure_moderation_rule_files(fallback)
        return fallback

    if config.active_model not in config.models:
        config.active_model = next(iter(config.models))
    save_config(config, config_file)
    ensure_moderation_rule_files(config)
    return config


def save_config(config: Config, config_file: Path | None = None) -> Path:
    target_file = config_file or get_config_file()
    target_file.write_text(
        yaml.safe_dump(
            config.model_dump(mode="json", exclude_none=True),
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return target_file


def build_config_manager(fallback: Config) -> ConfigManager:
    return ConfigManager(load_config(fallback))
