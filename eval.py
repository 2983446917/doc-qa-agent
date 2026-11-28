"""eval.py —— 用 20 条评测集量这套 RAG：综合通过率、要点命中、出处标注、拒答准确率。

评测集（eval_set.json）：10 条正常题 + 5 条边界题 + 5 条「文档里没有答案」题。

判分规则（规则判分，不用 LLM 打分，保证可复现）：
    正常/边界题：要点命中 **且** 用 [n] 标了出处 → 通过
    无答案题  ：必须拒答（说"没有提到"），编了就算错

为什么把「出处」算进通过条件：
    这个产品的卖点是"答案可追溯"。答得对但不说依据，用户没法核对，等于没解决信任问题。

跑：
    run eval.py                 # 改进后（按段落切 + 拒答阈值 0.12 + 严格 prompt + 要求出处）
    run eval.py --mode baseline # 改进前（500 字切 + 不拒答 + 宽松 prompt）
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from chunk import SAMPLE, chunk_text
from docqa import answer, build_index, split_by_paragraph

EVAL_SET = Path(__file__).with_name("eval_set.json")
def report_path(mode: str) -> Path:
    name = "eval_report_baseline.md" if mode == "baseline" else "eval_report.md"
    return Path(__file__).with_name(name)

REFUSE_WORDS = ("没有提到", "未提及", "没有找到", "无法回答", "不知道", "资料中没有")


def judge(item: dict, res: dict) -> dict:
    txt = res["answer"]
    refused = res["refused"] or any(w in txt for w in REFUSE_WORDS)
    cite = any(f"[{n}]" in txt for n in (1, 2, 3))

    if item["type"] == "no_answer":
        ok = refused
        return {"ok": ok, "why": "正确拒答" if ok else "编造了答案",
                "hit": False, "cite": cite, "refused": refused}

    hit = any(k in txt for k in item.get("expected_keywords", []))
    if hit and cite:
        return {"ok": True, "why": "要点+出处", "hit": True, "cite": True, "refused": refused}
    if hit:
        return {"ok": False, "why": "答对但没标出处", "hit": True, "cite": False, "refused": refused}
    if item["type"] == "boundary" and item.get("allow_refuse") and refused:
        return {"ok": True, "why": "允许拒答", "hit": False, "cite": cite, "refused": True}
    return {"ok": False, "why": "漏答" if not refused else "该答却拒答",
            "hit": False, "cite": cite, "refused": refused}


def run(mode: str) -> dict:
    spec = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    text = (SAMPLE.parent / spec["doc"]).read_text(encoding="utf-8")

    if mode == "baseline":
        chunks = chunk_text(text, size=500, overlap=50)
        kwargs = {"disable_refusal": True, "loose_prompt": True}
    else:
        chunks = split_by_paragraph(text)
        kwargs = {}

    index = build_index(chunks)
    rows = []
    t0 = time.perf_counter()
    for item in spec["items"]:
        res = answer(item["question"], chunks, index, **kwargs)
        verdict = judge(item, res)
        rows.append({"item": item, "res": res, **verdict})
        print(f"{'✓' if verdict['ok'] else '✗'} [{item['type']:<9}] {item['question'][:26]:<26} "
              f"top={res['top_score']:.3f} {verdict['why']}")

    total = len(rows)
    passed = sum(r["ok"] for r in rows)
    hits = sum(r["hit"] for r in rows)
    cites = sum(r["cite"] for r in rows)
    by_type = {}
    for t in ("normal", "boundary", "no_answer"):
        sub = [r for r in rows if r["item"]["type"] == t]
        by_type[t] = (sum(r["ok"] for r in sub), len(sub))

    stats = {
        "mode": mode,
        "chunks": len(chunks),
        "passed": passed, "total": total, "rate": passed / total,
        "hits": hits, "cites": cites,
        "by_type": by_type,
        "latency": sum(r["res"]["latency"] for r in rows) / total,
        "cost": sum(r["res"]["cost"] for r in rows),
        "wall": time.perf_counter() - t0,
    }

    lines = [
        f"# 评测报告（mode = {mode}）",
        "",
        "| 配置项 | 值 |",
        "|---|---|",
        f"| 切块策略 | {'500 字 / 重叠 50' if mode == 'baseline' else '按段落切'} |",
        f"| 块数 | {stats['chunks']} |",
        f"| 拒答阈值 | {'关闭' if mode == 'baseline' else '0.12'} |",
        f"| 系统提示 | {'宽松（只说乐于助人）' if mode == 'baseline' else '严格（只依据资料 + 无答案必须说没有 + 标注出处）'} |",
        "",
        "**判分规则**：正常/边界题 = 要点命中 **且** 用 `[n]` 标了出处；无答案题 = 必须拒答。",
        "",
        f"## 总览：**{passed}/{total} 综合通过（{stats['rate']:.0%}）**",
        "",
        "| 指标 | 数值 |",
        "|---|---|",
        f"| 综合通过 | {passed}/{total}（{stats['rate']:.0%}） |",
        f"| 要点命中 | {hits}/{total} |",
        f"| 出处标注 | {cites}/{total} |",
        f"| 正常题通过 | {by_type['normal'][0]}/{by_type['normal'][1]} |",
        f"| 边界题通过 | {by_type['boundary'][0]}/{by_type['boundary'][1]} |",
        f"| 无答案题正确拒答 | {by_type['no_answer'][0]}/{by_type['no_answer'][1]} |",
        f"| 平均响应 | {stats['latency']:.2f}s |",
        f"| 20 条总花费 | ¥{stats['cost']:.4f}（单次约 ¥{stats['cost'] / total:.5f}） |",
        "",
        "## 逐条结果",
        "",
        "| # | 类型 | 问题 | 最高相似度 | 要点 | 出处 | 判定 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        i = r["item"]
        lines.append(
            f"| {i['id']} | {i['type']} | {i['question']} | {r['res']['top_score']:.3f} | "
            f"{'✓' if r['hit'] else '—'} | {'✓' if r['cite'] else '—'} | {r['why']} |"
        )
    report_path(mode).write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\n=== 综合 {passed}/{total}（{stats['rate']:.0%}）｜要点 {hits}｜出处 {cites}｜"
          f"平均 {stats['latency']:.2f}s｜共 ¥{stats['cost']:.4f} ===")
    print(f"正常 {by_type['normal'][0]}/{by_type['normal'][1]}｜边界 {by_type['boundary'][0]}/{by_type['boundary'][1]}｜"
          f"无答案拒答 {by_type['no_answer'][0]}/{by_type['no_answer'][1]}")
    print(f"报告已写入 {report_path(mode).name}")
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "improved"], default="improved")
    args = ap.parse_args()
    run(args.mode)
