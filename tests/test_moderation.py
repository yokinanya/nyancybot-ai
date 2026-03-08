from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import nonebot
from nonebot.adapters.qq import Adapter as QQAdapter

_NONEBOT_READY = False


def ensure_nonebot() -> None:
    global _NONEBOT_READY
    if _NONEBOT_READY:
        return
    nonebot.init()
    driver = nonebot.get_driver()
    driver.register_adapter(QQAdapter)
    _NONEBOT_READY = True


class ModerationServiceTestCase(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ensure_nonebot()
        from plugins.nonebot_plugin_openai_qq_chat.config import (  # noqa: PLC0415
            Config,
            ConfigManager,
            ModerationConfig,
        )
        from plugins.nonebot_plugin_openai_qq_chat.moderation import (  # noqa: PLC0415
            ModerationDecision,
            ModerationProviderError,
            ModerationService,
        )
        from plugins.nonebot_plugin_openai_qq_chat.repository import ChatEventContext  # noqa: PLC0415

        cls.Config = Config
        cls.ConfigManager = ConfigManager
        cls.ChatEventContext = ChatEventContext
        cls.ModerationConfig = ModerationConfig
        cls.ModerationDecision = ModerationDecision
        cls.ModerationProviderError = ModerationProviderError
        cls.ModerationService = ModerationService

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.keyword_dir = Path(self.temp_dir.name) / "keywords"
        self.keyword_dir.mkdir()
        self.keyword_file = Path(self.temp_dir.name) / "keywords.yaml"
        self.keyword_file.write_text(
            """
keyword_dir: keywords
keyword_files:
  sexual.txt: sexual
  fraud_a.txt: fraud
  fraud_b.txt: fraud
  other.txt: other
regex_rules:
  - category: fraud
    reason: qr_code
    pattern: '(?:二维码|扫码进群)'
whitelist_patterns:
  - '^/reset$'
""".strip()
            + "\n",
            encoding="utf-8",
        )
        (self.keyword_dir / "sexual.txt").write_text(
            "约炮\n",
            encoding="utf-8",
        )
        (self.keyword_dir / "fraud_a.txt").write_text(
            "兼职日结\n",
            encoding="utf-8",
        )
        (self.keyword_dir / "fraud_b.txt").write_text(
            "兼职日结\n代办征信\n",
            encoding="utf-8",
        )
        (self.keyword_dir / "other.txt").write_text(
            "普通辱骂\n",
            encoding="utf-8",
        )
        self.context = self.ChatEventContext(
            session_id="session-1",
            user_id="user-1",
            event_type="C2CMessageCreateEvent",
            chat_type="c2c",
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def make_service(self, **moderation_overrides: object):
        moderation = self.ModerationConfig(
            keyword_file=str(self.keyword_file),
            **moderation_overrides,
        )
        config = self.Config(
            moderation=moderation,
            moderation_providers={
                "qwen_guard": {
                    "provider": "qwen_guard",
                    "api_key": "test-key",
                    "base_url": "https://example.com/v1",
                    "model": "Qwen/Qwen3Guard-Gen-0.6B",
                    "timeout": 1.2,
                }
            },
        )
        return self.ModerationService(self.ConfigManager(config))

    async def test_local_keyword_blocks_input(self) -> None:
        service = self.make_service(remote_enabled=False)

        decision = await service.moderate_input(self.context, "我想约炮")

        self.assertTrue(decision.blocked)
        self.assertEqual(decision.stage, "input")
        self.assertEqual(decision.provider, "local")
        self.assertEqual(decision.category, "sexual")
        self.assertEqual(decision.hit_type, "keyword")

    def test_txt_keywords_are_loaded_and_deduplicated(self) -> None:
        service = self.make_service(remote_enabled=False)

        rules = service._get_local_rules()  # noqa: SLF001

        self.assertEqual(rules.keywords["sexual"], ["约炮"])
        self.assertEqual(rules.keywords["fraud"], ["兼职日结", "代办征信"])
        self.assertEqual(rules.keywords["other"], ["普通辱骂"])

    async def test_keyword_matcher_uses_deduplicated_priority_order(self) -> None:
        service = self.make_service(remote_enabled=False)

        decision = await service.moderate_input(self.context, "我想约炮，然后再去兼职日结")

        self.assertTrue(decision.blocked)
        self.assertEqual(decision.category, "sexual")
        self.assertEqual(decision.reason, "keyword:约炮")

    async def test_local_regex_blocks_output(self) -> None:
        service = self.make_service(remote_enabled=False)

        decision = await service.moderate_output(self.context, "加我二维码，扫码进群")

        self.assertTrue(decision.blocked)
        self.assertEqual(decision.stage, "output")
        self.assertEqual(decision.provider, "local")
        self.assertEqual(decision.category, "fraud")
        self.assertEqual(decision.hit_type, "regex")

    async def test_remote_failure_allows_input(self) -> None:
        service = self.make_service(local_rules_enabled=False)

        with patch.object(
            service,
            "_check_remote",
            AsyncMock(side_effect=self.ModerationProviderError("timeout")),
        ):
            decision = await service.moderate_input(self.context, "普通文本")

        self.assertFalse(decision.blocked)
        self.assertEqual(decision.stage, "input")
        self.assertEqual(decision.provider, "qwen_guard")

    async def test_remote_failure_blocks_output(self) -> None:
        service = self.make_service(local_rules_enabled=False)

        with patch.object(
            service,
            "_check_remote",
            AsyncMock(side_effect=self.ModerationProviderError("timeout")),
        ):
            decision = await service.moderate_output(self.context, "普通回复")

        self.assertTrue(decision.blocked)
        self.assertEqual(decision.stage, "output")
        self.assertEqual(decision.provider, "qwen_guard")
        self.assertEqual(decision.category, "other")
        self.assertIn("remote_failure", decision.reason)

    async def test_remote_failure_allows_output_when_remote_force_disabled(self) -> None:
        service = self.make_service(local_rules_enabled=False, remote_force=False)

        with patch.object(
            service,
            "_check_remote",
            AsyncMock(side_effect=self.ModerationProviderError("timeout")),
        ):
            decision = await service.moderate_output(self.context, "普通回复")

        self.assertFalse(decision.blocked)
        self.assertEqual(decision.stage, "output")
        self.assertEqual(decision.provider, "qwen_guard")
        self.assertEqual(decision.reason, "timeout")

    async def test_remote_blocked_input(self) -> None:
        service = self.make_service(local_rules_enabled=False)

        with patch.object(
            service,
            "_check_remote",
            AsyncMock(
                return_value=self.ModerationDecision(
                    action="block",
                    stage="input",
                    provider="qwen_guard",
                    category="fraud",
                    reason="remote_hit",
                    hit_type="remote",
                    block_message="blocked",
                )
            ),
        ):
            decision = await service.moderate_input(self.context, "普通文本")

        self.assertTrue(decision.blocked)
        self.assertEqual(decision.provider, "qwen_guard")
        self.assertEqual(decision.category, "fraud")

    async def test_whitelist_skips_remote(self) -> None:
        service = self.make_service(local_rules_enabled=True)

        with patch.object(service, "_check_remote", AsyncMock()) as check_remote:
            decision = await service.moderate_input(self.context, "/reset")

        self.assertFalse(decision.blocked)
        check_remote.assert_not_awaited()

    def test_qwen_guard_parser(self) -> None:
        service = self.make_service()

        decision = service._parse_qwen_guard_result(  # noqa: SLF001
            stage="output",
            provider_alias="qwen_guard",
            raw_text="Safety: Unsafe\nCategories: Violent\nRefusal: No",
        )

        self.assertIsNotNone(decision)
        self.assertTrue(decision.blocked)
        self.assertEqual(decision.category, "violence")

    def test_qwen_guard_category_mapping(self) -> None:
        service = self.make_service()

        fraud_decision = service._parse_qwen_guard_result(  # noqa: SLF001
            stage="input",
            provider_alias="qwen_guard",
            raw_text="Safety: Unsafe\nCategories: Non-violent Illegal Acts\nRefusal: No",
        )
        self.assertIsNotNone(fraud_decision)
        self.assertEqual(fraud_decision.category, "fraud")

        self_harm_decision = service._parse_qwen_guard_result(  # noqa: SLF001
            stage="input",
            provider_alias="qwen_guard",
            raw_text="Safety: Unsafe\nCategories: Suicide & Self-Harm\nRefusal: Yes",
        )
        self.assertIsNotNone(self_harm_decision)
        self.assertEqual(self_harm_decision.category, "self_harm")

        politics_decision = service._parse_qwen_guard_result(  # noqa: SLF001
            stage="input",
            provider_alias="qwen_guard",
            raw_text="Safety: Unsafe\nCategories: Politically Sensitive Topics\nRefusal: Yes",
        )
        self.assertIsNotNone(politics_decision)
        self.assertEqual(politics_decision.category, "politics")

    def test_qwen_guard_output_messages(self) -> None:
        service = self.make_service()

        messages = service._build_qwen_guard_messages(  # noqa: SLF001
            stage="output",
            text="这里是助手回复",
            prompt="用户原始问题",
        )

        self.assertEqual(
            messages,
            [
                {"role": "user", "content": "用户原始问题"},
                {"role": "assistant", "content": "这里是助手回复"},
            ],
        )


if __name__ == "__main__":
    unittest.main()
