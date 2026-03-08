import nonebot
from nonebot.adapters.qq import Adapter as QQAdapter

nonebot.init()

driver = nonebot.get_driver()
driver.register_adapter(QQAdapter)
nonebot.load_plugins("src/plugins")

app = nonebot.get_asgi()


if __name__ == "__main__":
    nonebot.run()
