"""llm.py —— 把"调用 DeepSeek 接口"这件事封装成一个函数 chat()。

为什么要有这个文件：
1. 后面写 agent.py 时会反复调模型。每次都手写十几行 requests.post 会重复到吐。
2. 真实网络会超时、会被限流、会余额不足。这些破事必须在**一个地方**处理掉，
   否则你在 agent 代码里到处写 try/except，逻辑就废了。

只依赖 requests，不装 openai 官方 SDK —— 这样你能看清 HTTP 层到底发了什么。

用法：
    from llm import chat
    out = chat([{"role": "user", "content": "你好"}])
    print(out["content"])
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import requests

# ---------------------------------------------------------------------------
# 常量：接口地址、默认模型、.env 文件位置
# ---------------------------------------------------------------------------

# base_url：所有请求的公共前缀。DeepSeek 走 OpenAI 兼容格式，所以路径是 /chat/completions
BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")

# 模型名。2026-11 官方文档：deepseek-flash（便宜快）/ deepseek-v4-pro（贵强）
MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")

# .env 放在 llm.py 同一个文件夹（agent-30d/.env）
ENV_FILE = Path(__file__).with_name(".env")

# 哪些 HTTP 状态码值得"再试一次"
# 429=限流，500/502/503/504=服务器那边的问题。这些是"过几秒可能就好了"。
# 400/401/402/422 是"你自己写错了/没交钱"，重试一万次也没用，直接报错。
RETRYABLE_STATUS = {429, 500, 502, 503, 504}

# 价格表（元 / 百万 tokens），2026-11 官方页面，deepseek-flash
# 输入分"缓存命中/未命中"，输出不分。这里用高峰价，算出来是**上限**，不会低估。
PRICE_IN_MISS_PEAK = 2.0
PRICE_OUT_PEAK = 8.0


class ChatError(Exception):
    """调用模型失败。

    e.kind 告诉你失败类型，方便上层决定"要不要继续"：
      auth      Key 不对
      balance   余额不足
      rate     限流
      timeout   超时
      network   连不上
      server    服务端 5xx
      badreq    请求体写错
      parse     返回的东西不是预期 JSON
    """

    def __init__(self, kind: str, message: str, status: int | None = None):
        super().__init__(message)
        self.kind = kind
        self.status = status


# ---------------------------------------------------------------------------
# 读 Key
# ---------------------------------------------------------------------------

def mask_key(key: str) -> str:
    """打日志时不要把完整 Key 打出来。sk-abcdefg...wxyz"""
    if not key:
        return "(空)"
    if len(key) <= 12:
        return key[:3] + "***"
    return f"{key[:6]}...{key[-4:]}"


def load_api_key() -> str:
    """按优先级拿 Key：环境变量 DEEPSEEK_API_KEY > agent-30d/.env 文件。

    为什么要有两步：环境变量是"临时用一次"，.env 是"这台机器上长期用"。
    """
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if key:
        return key

    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("DEEPSEEK_API_KEY="):
                value = line.split("=", 1)[1].strip()
                return value.strip('"').strip("'").strip()
    return ""


# ---------------------------------------------------------------------------
# 把 HTTP 状态码翻译成"人话 + 下一步做什么"
# ---------------------------------------------------------------------------

def _explain_status(status: int, body: str) -> tuple[str, str]:
    if status == 400:
        return ("badreq", "请求体格式错了（400）。通常是把 messages 结构写坏了，或者模型名拼错。")
    if status == 401:
        return ("auth", "API Key 不对（401）。回去跑 run set_key.py 重新存一次 Key。")
    if status == 402:
        return ("balance", "余额不足（402）。去 platform.deepseek.com 充值。")
    if status == 422:
        return ("badreq", "参数错了（422）。看上面返回的 error 字段写了哪个参数不对。")
    if status == 429:
        return ("rate", "被限流了（429）。并发太高，等几秒再发。")
    if status >= 500:
        return ("server", f"服务器出问题（{status}）。等几十秒再试，一直这样就去看 status.deepseek.com。")
    return ("other", f"HTTP {status}。返回内容：{body[:300]}")


# ---------------------------------------------------------------------------
# 核心：chat()
# ---------------------------------------------------------------------------

def chat(
    messages: list[dict],
    *,
    model: str = MODEL,
    thinking: bool = False,
    reasoning_effort: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    tools: list | None = None,
    tool_choice: str | None = None,
    timeout: float = 30.0,
    max_attempts: int = 3,
    verbose: bool = False,
    api_key: str | None = None,
    base_url: str | None = None,
) -> dict:
    """发一轮对话，返回 dict：

        content     模型最终回答（str）
        reasoning   思考过程（只有 thinking=True 时才有，否则 None）
        tool_calls  模型要求调用的工具列表（没要求就是 None）
        usage       {"prompt_tokens": int, "completion_tokens": int, ...}
        elapsed     这次成功请求花了多少秒
        attempts    总共试了几次（>1 说明重试生效了）
        model       实际用的模型名

    messages 的格式（OpenAI 兼容）：
        [{"role": "system",    "content": "你是一个助手"},
         {"role": "user",      "content": "你好"},
         {"role": "assistant", "content": "你好，有什么可以帮你"}]

    tools        工具说明书列表（结构见 agent.py 的 TOOLS）。传了它，模型才可能要求调工具。
    timeout      一次请求最多等几秒。默认 30 秒。
    max_attempts 总共最多试几次（含第一次）。默认 3。
    thinking     True=开思考模式（慢、贵、准）；False=关（快、便宜，日常够用）。
    """
    key = (api_key or load_api_key()).strip()
    if not key:
        raise ChatError(
            "auth",
            "没找到 API Key。先在 agent-30d 目录下运行：run set_key.py",
        )

    url = f"{(base_url or BASE_URL).rstrip('/')}/chat/completions"

    payload: dict = {"model": model, "messages": messages, "stream": False}
    # 思考模式：官方默认是**开着**的，这里默认关掉，因为我们要的是快和省。
    # temperature 在思考模式下无效，所以只有关掉思考时才传。
    if thinking:
        payload["thinking"] = {"type": "enabled"}
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
    else:
        payload["thinking"] = {"type": "disabled"}
        if temperature is not None:
            payload["temperature"] = temperature
    if max_tokens:
        payload["max_tokens"] = max_tokens
    if tools:
        # 工具说明书：告诉模型"你有哪些工具、参数长什么样"
        payload["tools"] = tools
        if tool_choice:
            payload["tool_choice"] = tool_choice

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {key}",
    }

    last_error: ChatError | None = None

    for attempt in range(1, max_attempts + 1):
        started = time.perf_counter()
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        except requests.exceptions.Timeout:
            last_error = ChatError("timeout", f"等了 {timeout} 秒没回应，超时了。")
        except requests.exceptions.ConnectionError as exc:
            last_error = ChatError(
                "network",
                "连不上 api.deepseek.com。检查：① 网通不通（浏览器打开 deepseek.com）"
                f"② 有没有挂代理/梯子。原始错误：{str(exc)[:120]}",
            )
        else:
            elapsed = time.perf_counter() - started
            if resp.status_code == 200:
                try:
                    data = resp.json()
                    choice = data["choices"][0]["message"]
                except (ValueError, KeyError, IndexError) as exc:
                    raise ChatError("parse", f"返回的不是预期的 JSON：{resp.text[:300]}") from exc
                return {
                    "content": choice.get("content") or "",
                    "reasoning": choice.get("reasoning_content"),
                    "reasoning_content": choice.get("reasoning_content"),
                    "tool_calls": choice.get("tool_calls"),
                    "usage": data.get("usage", {}),
                    "elapsed": elapsed,
                    "attempts": attempt,
                    "model": data.get("model", model),
                }

            kind, human = _explain_status(resp.status_code, resp.text)
            last_error = ChatError(kind, human, status=resp.status_code)
            if resp.status_code not in RETRYABLE_STATUS:
                # 不可重试：立刻抛，别浪费用户时间
                raise last_error

        if attempt == max_attempts:
            break

        # 指数退避：1s, 2s, 4s… 再加一点随机抖动，避免多进程同时重试撞一起
        wait = min(2 ** (attempt - 1), 8) + random.uniform(0, 0.3)
        if verbose:
            print(f"  [第 {attempt} 次失败] {last_error.kind}：{last_error}")
            print(f"  [等待 {wait:.1f} 秒后重试]")
        time.sleep(wait)

    assert last_error is not None
    raise ChatError(
        last_error.kind,
        f"{last_error}（一共试了 {max_attempts} 次都失败）",
        status=last_error.status,
    )


def estimate_cost(usage: dict) -> float:
    """按高峰价粗算这次花了多少元（上限，实际只会更便宜）。"""
    p = usage.get("prompt_tokens", 0) or 0
    c = usage.get("completion_tokens", 0) or 0
    return p / 1_000_000 * PRICE_IN_MISS_PEAK + c / 1_000_000 * PRICE_OUT_PEAK


if __name__ == "__main__":
    # 直接 `run llm.py` 会走这里：做一次最小自检
    print(f"接口：{BASE_URL}")
    print(f"模型：{MODEL}")
    print(f"Key ：{mask_key(load_api_key())}")
    try:
        out = chat([{"role": "user", "content": "只回复两个字：收到"}], verbose=True)
    except ChatError as exc:
        print(f"\n[失败] {exc.kind}：{exc}")
        raise SystemExit(1)
    print(f"\n[成功] 用时 {out['elapsed']:.2f} 秒｜尝试 {out['attempts']} 次")
    print(f"回复：{out['content']}")
    print(f"tokens：{out['usage']}")
