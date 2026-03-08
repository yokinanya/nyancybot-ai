from __future__ import annotations

import unittest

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


class CommandParsingTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ensure_nonebot()
        from plugins.nonebot_plugin_openai_qq_chat import _is_reset_command  # noqa: PLC0415

        cls.is_reset_command = staticmethod(_is_reset_command)

    def test_reset_commands_require_slash_prefix(self) -> None:
        self.assertTrue(self.is_reset_command("/reset"))
        self.assertTrue(self.is_reset_command("/重置"))
        self.assertFalse(self.is_reset_command("reset"))
        self.assertFalse(self.is_reset_command("重置"))

if __name__ == "__main__":
    unittest.main()
