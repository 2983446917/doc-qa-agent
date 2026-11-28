"""search.py —— RAG 第二步：把问题变成向量，找出最相关的块。

实现方式：**词频-逆文档频率（TF-IDF）+ 余弦相似度**，纯标准库，不装包、不调 API。
为什么不用 embedding：DeepSeek 没有 embedding 接口；先用 TF-IDF 建立基线，
之后换 embedding 才有"改前 / 改后"的对比数字（见 eval_report.md）。

中文分词：没有空格，所以用「字符二元组（bigram）」，例如 "为什么切块" → ["为什","什么","么切","切块"]。
"""

import math
from collections import Counter

from chunk import SAMPLE


# ---------------------------------------------------------------- 分词
def tokenize(text: str) -> list[str]:
    """中文按字符 bigram 切，英文/数字按整串切（小写），标点空白丢掉。"""
    tokens: list[str] = []
    word = ""
    prev_cn = ""

    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":
            if word:
                tokens.append(word.lower())
                word = ""
            if prev_cn:
                tokens.append(prev_cn + ch)
            prev_cn = ch
        elif ch.isalnum():
            prev_cn = ""
            word += ch
        else:
            if word:
                tokens.append(word.lower())
                word = ""
            prev_cn = ""

    if word:
        tokens.append(word.lower())
    return tokens


# ---------------------------------------------------------------- 建索引
def build_index(chunks: list[str]) -> dict:
    """给每块建 {词: 权重} 向量，并记录每块向量的长度（余弦要用）。"""
    counters = [Counter(tokenize(c)) for c in chunks]
    n = len(chunks)

    df: Counter = Counter()
    for c in counters:
        for tok in set(c):          # set 去重：同一块里出现多次只算 1 块
            df[tok] += 1

    # idf 平滑：+1 避免除零；再 +1 保证只出现过一次的词权重也不为 0
    idf = {tok: math.log((n + 1) / (d + 1)) + 1 for tok, d in df.items()}

    vectors, norms = [], []
    for c in counters:
        total = sum(c.values()) or 1
        vec = {tok: (cnt / total) * idf[tok] for tok, cnt in c.items()}
        vectors.append(vec)
        norms.append(math.sqrt(sum(w * w for w in vec.values())) or 1.0)

    return {"chunks": chunks, "idf": idf, "vectors": vectors, "norms": norms}


# ---------------------------------------------------------------- 余弦
def cosine(a: dict, b: dict, norm_a: float = 0.0, norm_b: float = 0.0) -> float:
    """cos = (a·b) / (|a|·|b|)，取值 0~1。"""
    dot = sum(w * b.get(tok, 0.0) for tok, w in a.items())
    if not norm_a:
        norm_a = math.sqrt(sum(w * w for w in a.values()))
    if not norm_b:
        norm_b = math.sqrt(sum(w * w for w in b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


# ---------------------------------------------------------------- 检索
def search(query: str, index: dict, top_k: int = 3) -> list[tuple[float, int, str]]:
    """返回 [(相似度, 块编号, 块内容), ...]，按相似度降序，最多 top_k 条。"""
    q_tokens = [t for t in tokenize(query) if t in index["idf"]]
    if not q_tokens:
        return []
    qc = Counter(q_tokens)
    total = sum(qc.values())
    qvec = {tok: (cnt / total) * index["idf"][tok] for tok, cnt in qc.items()}
    qnorm = math.sqrt(sum(w * w for w in qvec.values()))

    scored = [
        (cosine(qvec, vec, qnorm, index["norms"][i]), i)
        for i, vec in enumerate(index["vectors"])
    ]
    scored.sort(reverse=True)
    return [(s, i, index["chunks"][i]) for s, i in scored[:top_k]]


# ---------------------------------------------------------------- 切块策略
def split_by_paragraph(text: str) -> list[str]:
    """按段落切块：每段一个块。适合结构清晰的文档，块是完整语义单元。"""
    return [p.strip() for p in text.splitlines() if p.strip()]


# ---------------------------------------------------------------- 自测
QUERIES = [
    ("为什么要切块", "切块"),
    ("余弦相似度怎么算的", "余弦"),
    ("今天西安天气怎么样", None),
]


def main() -> None:
    text = SAMPLE.read_text(encoding="utf-8")
    chunks = split_by_paragraph(text)
    index = build_index(chunks)
    print(f"原文 {len(text)} 字 → {len(chunks)} 块 → 词表 {len(index['idf'])} 个 token\n")

    for query, must_contain in QUERIES:
        results = search(query, index)
        print(f"【问题】{query}")
        for score, i, chunk in results:
            print(f"   {score:.3f}  第 {i + 1} 块：{chunk[:36]}…")
        top_score = results[0][0] if results else 0.0
        if must_contain is None:
            assert top_score < 0.12, f"无关问题最高分应该低，现在是 {top_score:.3f}"
            print("   → 最高分很低 ✅ 该拒答\n")
        else:
            assert must_contain in results[0][2], f"第 1 名不含「{must_contain}」"
            print(f"   → 第 1 名命中「{must_contain}」✅\n")

    print("[通过] 三个问题都符合预期")


if __name__ == "__main__":
    main()
