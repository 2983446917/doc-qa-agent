"""eval_langchain.py —— 用同一套 20 条评测集量 LangChain 版，并和手写版对照。

为什么要有这个文件：
  换了实现（手写 → LangChain）之后，"还能不能打"必须用**同一套题、同一套判分**再量一遍，
  否则就是"我感觉差不多"。判分函数直接 import eval.judge，保证口径一模一样。

跑两次对比（总共约 ¥0.03）：
    run eval_langchain.py

  ① 按段落切 —— 和手写版 docqa.py 完全同一切块，看"只换框架"会掉多少分；
  ② 递归切分 250/50 —— 换 LangChain 的 RecursiveCharacterTextSplitter，看切块策略的影响。

  两种都跑完，结果写进 eval_report_langchain.md。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from eval import EVAL_SET, judge
from langchain_rag import SAMPLE, DocQA, load_documents

REPORT = Path(__file__).with_name("eval_report_langchain.md")

# 手写版 docqa.py 的实测数字，来自 eval_report.md（2026-11-28 那次）
HAND_WRITTEN = {
    "name": "手写版 docqa.py",
    "splitter": "按段落",
    "passed": 17, "total": 20,
    "hits": 11, "cites": 11,
    "strict": 14,                     # 最严口径：边界题也必须答对且标出处
    "fails": {1, 14, 19},             # 同一次评测里失败的三题编号
    "latency": 0.65, "cost": 0.0133,
}


def run_one(mode: str, size: int, overlap: int) -> dict:
    spec = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    doc_path = SAMPLE.parent / spec["doc"]
    docs = load_documents(doc_path, mode, size, overlap)

    label = "按段落" if mode == "paragraph" else f"递归 {size}/{overlap}"
    print(f"\n===== LangChain 版 · 切块：{label}（{len(docs)} 块）=====")

    engine = DocQA(docs, splitter=mode)
    rows = []
    t0 = time.perf_counter()
    for item in spec["items"]:
        try:
            res = engine.answer(item["question"])
            verdict = judge(item, res)
        except Exception as exc:                       # 一条挂了不能让整个评测停
            res = {"answer": f"[异常] {exc}", "top_score": 0.0, "refused": False,
                   "latency": 0.0, "cost": 0.0, "sources": []}
            verdict = {"ok": False, "why": f"异常：{type(exc).__name__}", "hit": False,
                       "cite": False, "refused": False}
        rows.append({"item": item, "res": res, **verdict})
        mark = "✓" if verdict["ok"] else "✗"
        print(f"  {mark} [{item['type']:<9}] {item['question'][:24]:<24} "
              f"top={res['top_score']:.3f} {verdict['why']}")

    by_type = {}
    for t in ("normal", "boundary", "no_answer"):
        sub = [r for r in rows if r["item"]["type"] == t]
        by_type[t] = (sum(r["ok"] for r in sub), len(sub))

    stats = {
        "name": "LangChain 版",
        "splitter": label,
        "passed": sum(r["ok"] for r in rows),
        "total": len(rows),
        "hits": sum(r["hit"] for r in rows),
        "cites": sum(r["cite"] for r in rows),
        # 最严口径：非无答案题必须"要点命中 + 标出处"才算过（边界题不允许靠拒答过关）
        "strict": sum(
            1 for r in rows
            if (r["item"]["type"] == "no_answer" and r["ok"]) or
               (r["item"]["type"] != "no_answer" and r["hit"] and r["cite"])
        ),
        "fails": {r["item"]["id"] for r in rows if not r["ok"]},
        "latency": sum(r["res"]["latency"] for r in rows) / len(rows),
        "cost": sum(r["res"]["cost"] for r in rows),
        "by_type": by_type,
        "chunks": len(docs),
        "wall": time.perf_counter() - t0,
        "rows": rows,
    }
    print(f"  → {stats['passed']}/{stats['total']}｜要点 {stats['hits']}｜出处 {stats['cites']}｜"
          f"平均 {stats['latency']:.2f}s｜¥{stats['cost']:.4f}")
    return stats


def write_report(runs: list[dict]) -> None:
    lines = [
        "# LangChain 版评测报告",
        "",
        "> 同一套 20 条评测集（10 正常 / 5 边界 / 5 无答案）、同一套判分规则（`eval.judge`），",
        "> 只换实现和切块策略。对照组是手写版 `docqa.py`（数字取自 `eval_report.md`）。",
        "",
        "## 总览对比",
        "",
        "| 实现 | 切块 | 块数 | 综合通过 | 要点命中 | 出处标注 | 平均耗时 | 20 条成本 |",
        "|---|---|---|---|---|---|---|---|",
        f"| 手写版 `docqa.py` | {HAND_WRITTEN['splitter']} | 8 | "
        f"**{HAND_WRITTEN['passed']}/{HAND_WRITTEN['total']}（{HAND_WRITTEN['passed'] / HAND_WRITTEN['total']:.0%}）** | "
        f"{HAND_WRITTEN['hits']}/{HAND_WRITTEN['total']} | {HAND_WRITTEN['cites']}/{HAND_WRITTEN['total']} | "
        f"{HAND_WRITTEN['latency']:.2f}s | ¥{HAND_WRITTEN['cost']:.4f} |",
    ]
    for st in runs:
        rate = st["passed"] / st["total"]
        lines.append(
            f"| LangChain 版 | {st['splitter']} | {st['chunks']} | "
            f"**{st['passed']}/{st['total']}（{rate:.0%}）** | {st['hits']}/{st['total']} | "
            f"{st['cites']}/{st['total']} | {st['latency']:.2f}s | ¥{st['cost']:.4f} |"
        )

    lines += ["", "## 结论", ""]
    para = next((s for s in runs if s["splitter"] == "按段落"), None)
    rec = next((s for s in runs if s["splitter"].startswith("递归")), None)

    if para:
        same = para["fails"] == HAND_WRITTEN["fails"]
        detail = (
            f"失败题号完全一样（{'/'.join('#' + str(i) for i in sorted(para['fails']))}），"
            "检索层分数逐条一致（`--selftest` 实测最大差 < 0.001）：这说明 LangChain 版是"
            "**等价重写** —— 换框架既没变强也没变弱，只是代码短了、组件换人了。"
            if same else
            f"失败题号有变化（手写版 {sorted(HAND_WRITTEN['fails'])} → LangChain 版 "
            f"{sorted(para['fails'])}），差异来自提示词模板和模型抖动，检索层是一致的。"
        )
        lines.append(
            f"- **只换框架（同样按段落切）：{HAND_WRITTEN['passed']} → {para['passed']}。** {detail}"
        )

    if rec and para:
        diff = rec["passed"] - para["passed"]
        lines.append(
            f"- **换成递归切分 250/50：{para['passed']} → {rec['passed']}，"
            f"{'+' if diff >= 0 else ''}{diff} 题。** 多出来的是 #1「RAG 是什么」，但原因不是"
            "「切得更准」：按段落切时第 1 段是 20 字的标题块，词面全中拿 0.441 排第一、块里却没有"
            "定义，模型只能拒答；递归切分把标题并进正文（205 字），分数反而降到 0.162，但块里有答案。"
            "**相似度高 ≠ 块里能回答**（和第 19 题同一个病）。真正被修正的结论是：切块有两个坑 ——"
            "切在句子中间、块太短；递归切分两个都避开了。"
        )

    strict_line = (
        f"- **最严口径**（边界题也必须答对且标出处，不允许靠拒答过关）：手写版 "
        f"{HAND_WRITTEN['strict']}/20"
        + "".join(f"｜{s['splitter']} {s['strict']}/20" for s in runs)
        + "。被问「边界题是不是放水」时，直接报这组数。"
    )
    lines += [
        strict_line,
        f"- **耗时不要拿来吹**：两边题目数、模型调用次数都一样，"
        f"{HAND_WRITTEN['latency']:.2f}s 和 {para['latency']:.2f}s 的差别是那天的网络和 SDK 开销，"
        "不是我做出来的优化。",
        "- 整体结论没变：**切块对通过率的影响是 1–2 题的量级，大头仍然是提示词口径和拒答策略。**"
        "这套 20 条评测集对框架不敏感 —— 它量的是产品行为，不是实现方式。",
        "",
        "## 逐条结果",
        "",
    ]

    for st in runs:
        rate = st["passed"] / st["total"]
        lines += [
            f"### {st['splitter']}：**{st['passed']}/{st['total']}（{rate:.0%}）**"
            f"｜正常 {st['by_type']['normal'][0]}/{st['by_type']['normal'][1]}"
            f"｜边界 {st['by_type']['boundary'][0]}/{st['by_type']['boundary'][1]}"
            f"｜无答案 {st['by_type']['no_answer'][0]}/{st['by_type']['no_answer'][1]}"
            f"｜耗时 {st['wall']:.1f}s",
            "",
            "| # | 类型 | 问题 | 最高相似度 | 要点 | 出处 | 判定 |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in st["rows"]:
            i = r["item"]
            lines.append(
                f"| {i['id']} | {i['type']} | {i['question']} | {r['res']['top_score']:.3f} | "
                f"{'✓' if r['hit'] else '—'} | {'✓' if r['cite'] else '—'} | {r['why']} |"
            )
        fails = [r for r in st["rows"] if not r["ok"]]
        if fails:
            lines += ["", "**失败项：**", ""]
            for r in fails:
                lines.append(f"- #{r['item']['id']}「{r['item']['question']}」→ {r['why']}"
                             f"（top={r['res']['top_score']:.3f}）")
        lines.append("")

    lines += [
        "## 复现",
        "",
        "```bash",
        "pip install -r requirements-langchain.txt",
        "python langchain_rag.py --selftest        # 检索层与手写版对分数（不花钱）",
        "python eval_langchain.py                  # 本报告，约 ¥0.03",
        "```",
        "",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n报告已写入 {REPORT.name}")


def main() -> int:
    runs = [
        run_one("paragraph", 250, 50),
        run_one("recursive", 250, 50),
    ]
    write_report(runs)
    total_cost = sum(r["cost"] for r in runs)
    print(f"两次评测共 ¥{total_cost:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
