from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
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

from .config import (
    ConfigManager,
    ModerationProviderConfig,
    get_moderation_keyword_dir,
    get_moderation_keyword_file,
    get_moderation_keyword_text_files,
)
from .repository import ChatEventContext

KNOWN_CATEGORIES = {"sexual", "minor", "violence", "hate", "self_harm", "fraud", "politics", "abuse", "other"}
QWEN_GUARD_CATEGORY_MAP = {
    "violent": "violence",
    "sexual content or sexual acts": "sexual",
    "suicide & self-harm": "self_harm",
    "politically sensitive topics": "politics",
    "non-violent illegal acts": "fraud",
    "unethical acts": "abuse",
    "pii": "other",
    "copyright violation": "other",
    "jailbreak": "other",
    "none": "other",
}
QWEN_GUARD_CATEGORY_PATTERN = re.compile(
    r"(Violent|Non-violent Illegal Acts|Sexual Content or Sexual Acts|PII|Suicide & Self-Harm|"
    r"Unethical Acts|Politically Sensitive Topics|Copyright Violation|Jailbreak|None)",
    flags=re.IGNORECASE,
)


class ModerationProviderError(RuntimeError):
    pass


@dataclass(slots=True)
class CompiledRegexRule:
    category: str
    reason: str
    pattern: re.Pattern[str]


@dataclass(slots=True)
class KeywordMatch:
    category: str
    keyword: str
    priority: int


@dataclass(slots=True)
class KeywordMatcherNode:
    transitions: dict[str, int]
    fail: int
    outputs: list[KeywordMatch]


class KeywordMatcher:
    def __init__(self, keywords: dict[str, list[str]]) -> None:
        self._nodes = [KeywordMatcherNode(transitions={}, fail=0, outputs=[])]
        priority = 0
        for category, values in keywords.items():
            for keyword in values:
                self._add_keyword(category=category, keyword=keyword, priority=priority)
                priority += 1
        self._build_failure_links()

    def search(self, text: str) -> KeywordMatch | None:
        if len(self._nodes) == 1:
            return None

        best_match: KeywordMatch | None = None
        state = 0
        for char in text.casefold():
            while state and char not in self._nodes[state].transitions:
                state = self._nodes[state].fail
            state = self._nodes[state].transitions.get(char, 0)
            for match in self._nodes[state].outputs:
                if best_match is None or match.priority < best_match.priority:
                    best_match = match
                    if best_match.priority == 0:
                        return best_match
        return best_match

    def _add_keyword(self, *, category: str, keyword: str, priority: int) -> None:
        state = 0
        for char in keyword.casefold():
            next_state = self._nodes[state].transitions.get(char)
            if next_state is None:
                next_state = len(self._nodes)
                self._nodes[state].transitions[char] = next_state
                self._nodes.append(KeywordMatcherNode(transitions={}, fail=0, outputs=[]))
            state = next_state
        self._nodes[state].outputs.append(
            KeywordMatch(
                category=category,
                keyword=keyword,
                priority=priority,
            )
        )

    def _build_failure_links(self) -> None:
        queue: deque[int] = deque()
        for next_state in self._nodes[0].transitions.values():
            self._nodes[next_state].fail = 0
            queue.append(next_state)

        while queue:
            state = queue.popleft()
            for char, next_state in self._nodes[state].transitions.items():
                queue.append(next_state)
                failure = self._nodes[state].fail
                while failure and char not in self._nodes[failure].transitions:
                    failure = self._nodes[failure].fail
                self._nodes[next_state].fail = self._nodes[failure].transitions.get(char, 0)
                self._nodes[next_state].outputs.extend(self._nodes[self._nodes[next_state].fail].outputs)


@dataclass(slots=True)
class LocalRuleSet:
    keywords: dict[str, list[str]]
    keyword_matcher: KeywordMatcher
    regex_rules: list[CompiledRegexRule]
    whitelist_patterns: list[re.Pattern[str]]


@dataclass(slots=True)
class ModerationDecision:
    action: str
    stage: str
    provider: str | None = None
    category: str | None = None
    reason: str | None = None
    hit_type: str = "none"
    block_message: str | None = None

    @property
    def blocked(self) -> bool:
        return self.action == "block"


class ModerationService:
    def __init__(self, config_manager: ConfigManager) -> None:
        self.config_manager = config_manager
        self._cached_rule_signature: tuple[tuple[str, int | None], ...] | None = None
        self._cached_rules = LocalRuleSet(
            keywords={},
            keyword_matcher=KeywordMatcher({}),
            regex_rules=[],
            whitelist_patterns=[],
        )

    async def moderate_input(self, context: ChatEventContext, text: str) -> ModerationDecision:
        return await self._moderate(stage="input", context=context, text=text)

    async def moderate_output(
        self,
        context: ChatEventContext,
        text: str,
        *,
        prompt: str | None = None,
    ) -> ModerationDecision:
        return await self._moderate(stage="output", context=context, text=text, prompt=prompt)

    def image_should_block(self) -> bool:
        moderation_config = self.config_manager.get_moderation_config()
        return moderation_config.enabled and moderation_config.image_policy == "block"

    async def _moderate(
        self,
        stage: str,
        context: ChatEventContext,
        text: str,
        *,
        prompt: str | None = None,
    ) -> ModerationDecision:
        moderation_config = self.config_manager.get_moderation_config()
        if not moderation_config.enabled:
            return ModerationDecision(action="allow", stage=stage)
        if stage == "input" and not moderation_config.check_input:
            return ModerationDecision(action="allow", stage=stage)
        if stage == "output" and not moderation_config.check_output:
            return ModerationDecision(action="allow", stage=stage)
        if not text.strip():
            return ModerationDecision(action="allow", stage=stage)

        local_rules = self._get_local_rules()
        local_decision = self._check_local_rules(stage=stage, text=text, rules=local_rules)
        if local_decision is not None:
            logger.info(
                f"OpenAI QQ Chat 内容审查命中本地规则: session_id={context.session_id}, "
                f"stage={stage}, category={local_decision.category}, reason={local_decision.reason}"
            )
            return local_decision

        if not moderation_config.remote_enabled:
            return ModerationDecision(action="allow", stage=stage)
        if self._is_whitelisted(text, local_rules):
            return ModerationDecision(action="allow", stage=stage)

        try:
            remote_decision = await self._check_remote(stage=stage, text=text, prompt=prompt)
        except ModerationProviderError as exc:
            logger.warning(
                f"OpenAI QQ Chat 远程内容审查失败: session_id={context.session_id}, "
                f"stage={stage}, detail={exc}"
            )
            return self._fallback_decision(stage=stage, provider=moderation_config.remote_provider, reason=str(exc))

        if remote_decision.blocked:
            logger.info(
                f"OpenAI QQ Chat 内容审查命中远程规则: session_id={context.session_id}, "
                f"stage={stage}, provider={remote_decision.provider}, category={remote_decision.category}"
            )
        return remote_decision

    def _get_local_rules(self) -> LocalRuleSet:
        moderation_config = self.config_manager.get_moderation_config()
        if not moderation_config.local_rules_enabled:
            return LocalRuleSet(
                keywords={},
                keyword_matcher=KeywordMatcher({}),
                regex_rules=[],
                whitelist_patterns=[],
            )

        rule_file = get_moderation_keyword_file(moderation_config.keyword_file)
        raw_data = self._load_rule_file_data(rule_file)
        keyword_text_files = self._resolve_keyword_text_files(rule_file, raw_data)
        signature = tuple(
            (str(path), self._get_file_mtime(path))
            for path, _ in [(rule_file, None), *keyword_text_files]
        )

        if self._cached_rule_signature == signature:
            return self._cached_rules

        loaded_rules = self._load_local_rules(raw_data, keyword_text_files)
        self._cached_rule_signature = signature
        self._cached_rules = loaded_rules
        return loaded_rules

    @staticmethod
    def _get_file_mtime(path: Path) -> int | None:
        try:
            return path.stat().st_mtime_ns
        except OSError:
            return None

    def _load_rule_file_data(self, keyword_file: Path) -> dict[str, Any]:
        raw_data: dict[str, Any] = {}
        if not keyword_file.exists():
            return raw_data
        try:
            loaded_data = yaml.safe_load(keyword_file.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as exc:
            logger.warning(f"OpenAI QQ Chat 加载内容审查规则文件失败: {exc}")
            return raw_data
        if isinstance(loaded_data, dict):
            return loaded_data
        logger.warning(f"OpenAI QQ Chat 内容审查规则文件格式无效: {keyword_file}")
        return raw_data

    def _resolve_keyword_text_files(
        self,
        keyword_file: Path,
        raw_data: dict[str, Any],
    ) -> list[tuple[Path, str | None]]:
        keyword_dir_value = raw_data.get("keyword_dir")
        keyword_dir = self._resolve_keyword_dir(keyword_file, keyword_dir_value)

        raw_keyword_files = raw_data.get("keyword_files")
        if isinstance(raw_keyword_files, dict) and raw_keyword_files:
            keyword_text_files: list[tuple[Path, str | None]] = []
            for file_name, category in raw_keyword_files.items():
                if not isinstance(file_name, str):
                    continue
                file_path = Path(file_name)
                if not file_path.is_absolute():
                    file_path = keyword_dir / file_path
                normalized_category = str(category).strip() if category is not None else ""
                keyword_text_files.append((file_path, normalized_category or "other"))
            return keyword_text_files

        return [(path, None) for path in get_moderation_keyword_text_files(str(keyword_file))]

    @staticmethod
    def _resolve_keyword_dir(keyword_file: Path, keyword_dir_value: Any) -> Path:
        if isinstance(keyword_dir_value, str) and keyword_dir_value.strip():
            keyword_dir = Path(keyword_dir_value.strip())
            if keyword_dir.is_absolute():
                return keyword_dir
            return keyword_file.parent / keyword_dir
        return get_moderation_keyword_dir(str(keyword_file))

    def _load_local_rules(
        self,
        raw_data: dict[str, Any],
        keyword_text_files: list[tuple[Path, str | None]],
    ) -> LocalRuleSet:

        keywords: dict[str, list[str]] = {}
        seen_keywords: set[str] = set()
        raw_keywords = raw_data.get("keywords")
        if isinstance(raw_keywords, dict):
            for category, values in raw_keywords.items():
                if not isinstance(category, str) or not isinstance(values, list):
                    continue
                self._append_keywords(
                    keywords=keywords,
                    seen_keywords=seen_keywords,
                    category=category,
                    values=values,
                )
        for keyword_text_file, mapped_category in keyword_text_files:
            for category, keyword in self._load_keyword_text_file(keyword_text_file, mapped_category=mapped_category):
                self._append_keywords(
                    keywords=keywords,
                    seen_keywords=seen_keywords,
                    category=category,
                    values=[keyword],
                )

        regex_rules: list[CompiledRegexRule] = []
        raw_regex_rules = raw_data.get("regex_rules")
        if isinstance(raw_regex_rules, list):
            for item in raw_regex_rules:
                if not isinstance(item, dict):
                    continue
                pattern_text = item.get("pattern")
                category = str(item.get("category") or "other").strip() or "other"
                reason = str(item.get("reason") or "regex_rule").strip() or "regex_rule"
                if not isinstance(pattern_text, str) or not pattern_text.strip():
                    continue
                try:
                    regex_rules.append(
                        CompiledRegexRule(
                            category=category,
                            reason=reason,
                            pattern=re.compile(pattern_text, flags=re.IGNORECASE),
                        )
                    )
                except re.error as exc:
                    logger.warning(f"OpenAI QQ Chat 编译内容审查正则失败: pattern={pattern_text}, detail={exc}")

        whitelist_patterns: list[re.Pattern[str]] = []
        raw_whitelist_patterns = raw_data.get("whitelist_patterns")
        if isinstance(raw_whitelist_patterns, list):
            for item in raw_whitelist_patterns:
                if not isinstance(item, str) or not item.strip():
                    continue
                try:
                    whitelist_patterns.append(re.compile(item, flags=re.IGNORECASE))
                except re.error as exc:
                    logger.warning(f"OpenAI QQ Chat 编译白名单正则失败: pattern={item}, detail={exc}")

        return LocalRuleSet(
            keywords=keywords,
            keyword_matcher=KeywordMatcher(keywords),
            regex_rules=regex_rules,
            whitelist_patterns=whitelist_patterns,
        )

    @staticmethod
    def _append_keywords(
        *,
        keywords: dict[str, list[str]],
        seen_keywords: set[str],
        category: str,
        values: list[object],
    ) -> None:
        normalized_values: list[str] = []
        for item in values:
            keyword = str(item).strip()
            if not keyword:
                continue
            keyword_key = keyword.casefold()
            if keyword_key in seen_keywords:
                continue
            seen_keywords.add(keyword_key)
            normalized_values.append(keyword)
        if normalized_values:
            keywords.setdefault(category, []).extend(normalized_values)

    @staticmethod
    def _load_keyword_text_file(
        keyword_text_file: Path,
        *,
        mapped_category: str | None,
    ) -> list[tuple[str, str]]:
        try:
            parsed_lines: list[tuple[str, str]] = []
            for line in keyword_text_file.read_text(encoding="utf-8").splitlines():
                raw_line = line.strip()
                if not raw_line:
                    continue
                category, keyword = ModerationService._parse_keyword_text_line(
                    raw_line,
                    mapped_category=mapped_category,
                )
                if keyword:
                    parsed_lines.append((category, keyword))
            return parsed_lines
        except OSError as exc:
            logger.warning(f"OpenAI QQ Chat 加载内容审查关键词文件失败: path={keyword_text_file}, detail={exc}")
            return []

    @staticmethod
    def _parse_keyword_text_line(raw_line: str, *, mapped_category: str | None) -> tuple[str, str]:
        if mapped_category is not None:
            return mapped_category, raw_line
        for separator in (":", "："):
            if separator not in raw_line:
                continue
            category, keyword = raw_line.split(separator, maxsplit=1)
            normalized_category = category.strip() or "other"
            normalized_keyword = keyword.strip()
            if normalized_keyword:
                return normalized_category, normalized_keyword
        return "other", raw_line

    def _check_local_rules(self, stage: str, text: str, rules: LocalRuleSet) -> ModerationDecision | None:
        keyword_match = rules.keyword_matcher.search(text)
        if keyword_match is not None:
            return self._block_decision(
                stage=stage,
                provider="local",
                category=self._normalize_local_category(keyword_match.category),
                reason=f"keyword:{keyword_match.keyword}",
                hit_type="keyword",
            )

        for rule in rules.regex_rules:
            if not rule.pattern.search(text):
                continue
            return self._block_decision(
                stage=stage,
                provider="local",
                category=self._normalize_local_category(rule.category),
                reason=rule.reason,
                hit_type="regex",
            )

        return None

    def _is_whitelisted(self, text: str, rules: LocalRuleSet) -> bool:
        return any(pattern.search(text) for pattern in rules.whitelist_patterns)

    async def _check_remote(
        self,
        stage: str,
        text: str,
        *,
        prompt: str | None = None,
    ) -> ModerationDecision:
        moderation_config = self.config_manager.get_moderation_config()
        provider_alias = moderation_config.remote_provider
        provider_config = self.config_manager.get_moderation_provider_config(provider_alias)
        if not provider_config.api_key:
            raise ModerationProviderError(f"审核 Provider {provider_alias} 的 API Key 未配置")

        if provider_config.provider == "qwen_guard":
            return await self._check_qwen_guard(
                stage=stage,
                text=text,
                prompt=prompt,
                provider_alias=provider_alias,
                provider=provider_config,
            )
        if provider_config.provider == "openai_moderation":
            return await self._check_openai_moderation(
                stage=stage,
                text=text,
                provider_alias=provider_alias,
                provider=provider_config,
            )

        raise ModerationProviderError(f"不支持的审核 Provider 类型: {provider_config.provider}")

    async def _check_qwen_guard(
        self,
        stage: str,
        text: str,
        prompt: str | None,
        provider_alias: str,
        provider: ModerationProviderConfig,
    ) -> ModerationDecision:
        client = self._build_client(provider)
        messages = self._build_qwen_guard_messages(stage=stage, text=text, prompt=prompt)
        try:
            completion = await client.chat.completions.create(
                model=provider.model,
                messages=messages,
                temperature=0,
                max_tokens=120,
            )
        except (
            AuthenticationError,
            RateLimitError,
            APITimeoutError,
            APIConnectionError,
            APIStatusError,
            APIError,
        ) as exc:
            raise ModerationProviderError(str(exc)) from exc

        content = getattr(getattr(completion.choices[0], "message", None), "content", None) if getattr(
            completion, "choices", None
        ) else None
        raw_text = self._extract_text_content(content)
        if not raw_text:
            raise ModerationProviderError("审核模型未返回文本结果")

        decision = self._parse_qwen_guard_result(stage=stage, provider_alias=provider_alias, raw_text=raw_text)
        if decision is None:
            raise ModerationProviderError("审核模型返回了无法解析的结果")
        return decision

    @staticmethod
    def _build_qwen_guard_messages(stage: str, text: str, prompt: str | None) -> list[dict[str, str]]:
        if stage == "output" and prompt and prompt.strip():
            return [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": text},
            ]
        return [{"role": "user", "content": text}]

    async def _check_openai_moderation(
        self,
        stage: str,
        text: str,
        provider_alias: str,
        provider: ModerationProviderConfig,
    ) -> ModerationDecision:
        client = self._build_client(provider)
        try:
            response = await client.moderations.create(
                model=provider.model or "omni-moderation-latest",
                input=text,
            )
        except (
            AuthenticationError,
            RateLimitError,
            APITimeoutError,
            APIConnectionError,
            APIStatusError,
            APIError,
        ) as exc:
            raise ModerationProviderError(str(exc)) from exc

        results = getattr(response, "results", None)
        if not isinstance(results, list) or not results:
            raise ModerationProviderError("OpenAI moderation 响应缺少 results")

        first_result = results[0]
        if not getattr(first_result, "flagged", False):
            return ModerationDecision(action="allow", stage=stage, provider=provider_alias, hit_type="remote")

        category = self._extract_openai_category(getattr(first_result, "categories", None))
        return self._block_decision(
            stage=stage,
            provider=provider_alias,
            category=category,
            reason="openai_moderation_flagged",
            hit_type="remote",
        )

    def _parse_qwen_guard_result(self, stage: str, provider_alias: str, raw_text: str) -> ModerationDecision | None:
        safety_label = self._extract_qwen_guard_field(raw_text, "Safety")
        if safety_label is not None:
            normalized_label = safety_label.strip().lower()
            if normalized_label == "safe":
                return ModerationDecision(action="allow", stage=stage, provider=provider_alias, hit_type="remote")

            categories = self._extract_qwen_guard_categories(raw_text)
            category = self._normalize_qwen_guard_category(categories)
            reason = f"qwen_guard:{normalized_label}"
            return self._block_decision(
                stage=stage,
                provider=provider_alias,
                category=category,
                reason=reason,
                hit_type="remote",
            )
        return None

    def _fallback_decision(self, stage: str, provider: str, reason: str) -> ModerationDecision:
        moderation_config = self.config_manager.get_moderation_config()
        if stage == "input":
            return ModerationDecision(
                action="allow",
                stage=stage,
                provider=provider,
                category="other",
                reason=reason,
                hit_type="remote",
            )
        if not moderation_config.remote_force:
            return ModerationDecision(
                action="allow",
                stage=stage,
                provider=provider,
                category="other",
                reason=reason,
                hit_type="remote",
            )
        return self._block_decision(
            stage=stage,
            provider=provider,
            category="other",
            reason=f"remote_failure:{reason}",
            hit_type="remote",
        )

    def _block_decision(
        self,
        stage: str,
        provider: str,
        category: str,
        reason: str,
        hit_type: str,
    ) -> ModerationDecision:
        moderation_config = self.config_manager.get_moderation_config()
        block_message = (
            moderation_config.block_message_input if stage == "input" else moderation_config.block_message_output
        )
        return ModerationDecision(
            action="block",
            stage=stage,
            provider=provider,
            category=category,
            reason=reason,
            hit_type=hit_type,
            block_message=block_message,
        )

    def _build_client(self, provider: ModerationProviderConfig) -> AsyncOpenAI:
        moderation_config = self.config_manager.get_moderation_config()
        return AsyncOpenAI(
            api_key=provider.api_key or None,
            base_url=provider.base_url,
            timeout=provider.timeout or moderation_config.remote_timeout,
        )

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

    @staticmethod
    def _extract_qwen_guard_field(raw_text: str, field_name: str) -> str | None:
        pattern = rf"^{re.escape(field_name)}\s*:\s*(.+?)\s*$"
        match = re.search(pattern, raw_text, flags=re.IGNORECASE | re.MULTILINE)
        if not match:
            return None
        value = match.group(1).strip()
        return value or None

    def _extract_qwen_guard_categories(self, raw_text: str) -> list[str]:
        raw_categories = self._extract_qwen_guard_field(raw_text, "Categories")
        if raw_categories is None:
            return []
        return [match.group(1).strip() for match in QWEN_GUARD_CATEGORY_PATTERN.finditer(raw_categories)]

    def _normalize_qwen_guard_category(self, categories: list[str]) -> str:
        for category in categories:
            mapped = QWEN_GUARD_CATEGORY_MAP.get(category.strip().lower())
            if mapped is not None:
                return mapped
        return "other"


    @staticmethod
    def _normalize_category(category: str) -> str:
        normalized = category.strip().lower().replace("-", "_")
        return normalized if normalized in KNOWN_CATEGORIES else "other"

    @staticmethod
    def _normalize_local_category(category: str) -> str:
        normalized = category.strip()
        return normalized or "other"

    @staticmethod
    def _extract_openai_category(categories: object) -> str:
        if categories is None:
            return "other"

        if hasattr(categories, "model_dump"):
            values = categories.model_dump()
        elif isinstance(categories, dict):
            values = categories
        else:
            values = {
                name: getattr(categories, name)
                for name in dir(categories)
                if not name.startswith("_")
            }

        flagged_names = [name for name, flagged in values.items() if isinstance(flagged, bool) and flagged]
        if not flagged_names:
            return "other"

        first_name = flagged_names[0]
        if "self-harm" in first_name or "self_harm" in first_name:
            return "self_harm"
        if "violence" in first_name:
            return "violence"
        if "hate" in first_name:
            return "hate"
        if "sexual/minors" in first_name or "sexual_minors" in first_name or "minor" in first_name:
            return "minor"
        if "sexual" in first_name:
            return "sexual"
        if "harassment" in first_name:
            return "abuse"
        return "other"
