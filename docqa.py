"""docqa.py —— 最小可用的 RAG（命令行版）。

流程：问题 → 检索 top-k 段 → 拼 prompt（只喂这几段）→ 模型只依据资料回答 → 标注出处
两个关键设计：
  1. **相似度低于阈值就拒答**，不把问题丢给模型（防止它编）
  2. **prompt 里强制"资料里没有就说没有"**，并要求用 [n] 标注用了哪段

跑：
    run docqa.py "为什么要切块"
    run docqa.py "余弦相似度怎么算" --top-k 2
    run docqa.py "今天西安天气"            ← 应该拒答
    run docqa.py "问题" --json            ← 给 eval.py 用
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from chunk import SAMPLE
from llm import ChatError, chat, estimate_cost
from search import build_index, search, split_by_paragraph

# 阈值来自实测：无关问题最高 0.085，相关问题 0.17~0.22 → 取中间 0.12
REFUSE_THRESHOLD = 0.12

SYSTEM_PROMPT = (
    "你是一个严谨的文档问答助手。规则：\n"
    "1. 只能依据【资料】中的内容回答，不得使用资料之外的任何知识。\n"
    "2. 如果资料里没有答案，必须原样回答：资料中没有提到。严禁猜测或编造。\n"
    "3. 回答要简洁，并在句末用 [n] 标注你用到的资料编号，例如：切块是为了控制上下文长度 [1]。\n"
    "4. 不要复述资料原文，用你自己的话概括。"
)

REFUSE_ANSWER = "资料中没有提到。"


def load_chunks(path: str | None = None) -> list[str]:
    """读文档并切成块。默认用 sample文档.txt，按段落切。"""
    p = SAMPLE if not path else SAMPLE.with_name(path)
    text = p.read_text(encoding="utf-8")
    return split_by_paragraph(text)


def build_prompt(question: str, hits: list[tuple[float, int, str]]) -> str:
    blocks = [f"【资料{n}】{text}" for n, (_s, _i, text) in enumerate(hits, 1)]
    return "\n\n".join(blocks) + f"\n\n【问题】{question}"


def answer(
    question: str,
    chunks: list[str],
    index: dict | None = None,
    *,
    top_k: int = 3,
    threshold: float = REFUSE_THRESHOLD,
    disable_refusal: bool = False,
    loose_prompt: bool = False,
) -> dict:
    """跑一次问答，返回结构化结果（给 CLI 和 eval.py 共用）。

    disable_refusal / loose_prompt 两个开关是给 eval.py 跑"改进前基线"用的。
    """
    index = index or build_index(chunks)
    hits = search(question, index, top_k=top_k)
    top_score = hits[0][0] if hits else 0.0

    # 第一道闸：检索都没命中，直接拒答，不花 token
    if not disable_refusal and (not hits or top_score < threshold):
        return {
            "question": question,
            "answer": REFUSE_ANSWER,
            "refused": True,
            "top_score": round(top_score, 3),
            "sources": [],
            "latency": 0.0,
            "cost": 0.0,
        }

    system = "你是一个乐于助人的助手。" if loose_prompt else SYSTEM_PROMPT
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": build_prompt(question, hits)},
    ]

    t0 = time.perf_counter()
    try:
        out = chat(messages, timeout=60, max_attempts=2, temperature=0.0)  # temperature=0：评测可复现
    except ChatError as exc:
        return {
            "question": question,
            "answer": f"[调用失败] {exc.kind}：{exc}",
            "refused": False,
            "top_score": round(top_score, 3),
            "sources": [],
            "latency": round(time.perf_counter() - t0, 2),
            "cost": 0.0,
        }

    text = out["content"].strip()
    # 第二道闸：模型自己说没有 → 标记为拒答
    refused = "没有提到" in text or "未提及" in text or "没有找到" in text

    sources = [
        {
            "n": n,
            "chunk": i + 1,
            "score": round(s, 3),
            "preview": t[:80].replace("\n", " "),
        }
        for n, (s, i, t) in enumerate(hits, 1)
    ]
    return {
        "question": question,
        "answer": text,
        "refused": refused,
        "top_score": round(top_score, 3),
        "sources": sources,
        "latency": round(out["elapsed"], 2),
        "cost": round(estimate_cost(out["usage"]), 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="文档问答（命令行版）")
    ap.add_argument("question", nargs="*", help="你的问题")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--file", default=None, help="doc-qa-agent 目录下的其它文档")
    ap.add_argument("--json", action="store_true", help="输出 JSON（给脚本用）")
    args = ap.parse_args()

    question = " ".join(args.question).strip()
    if not question:
        print('用法：run docqa.py "你的问题"')
        return 1

    chunks = load_chunks(args.file)
    result = answer(question, chunks, top_k=args.top_k)

    if args.json:
        print(json.dumps(result, ensure_ascii=False))
        return 0

    print("=" * 60)
    print(f"问题：{question}")
    print(f"检索：最高相似度 {result['top_score']}（拒答阈值 {REFUSE_THRESHOLD}）")
    print("=" * 60)
    print(f"\n回答：{result['answer']}\n")
    if result["sources"]:
        print("出处：")
        for s in result["sources"]:
            print(f"  [{s['n']}] 第 {s['chunk']} 段（相似度 {s['score']}）：{s['preview']}…")
    else:
        print("出处：（检索未命中，已直接拒答，没有调用模型）")
    print(f"\n耗时 {result['latency']}s｜本次花费约 ¥{result['cost']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
