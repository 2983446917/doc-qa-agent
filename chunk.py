"""chunk.py —— 把长文档切成小块（RAG 第一步）。

今天你要手写的就是 chunk_text()。
"""

from pathlib import Path

SAMPLE = Path(__file__).with_name("sample文档.txt")


def chunk_text(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    """把 text 切成若干块，每块大约 size 个字，相邻块重叠 overlap 个字。

    要求：
      1. 优先在段落边界（换行）处切，别把句子拦腰砍断
      2. 每块长度不超过 size + overlap，尽量接近 size
      3. 空块不要，块首尾的空白去掉
      4. 返回 list[str]

    提示（按这个顺序想）：
      第一步：把 text 按空行/换行拆成段落列表 paragraphs
      第二步：准备一个"当前块"字符串 buf 和一个结果列表 chunks
      第三步：逐段往 buf 里加；如果加上这一段后超过 size，就
              a) 把 buf 收进 chunks
              b) 新 buf 从头开始，但先保留上一块最后 overlap 个字符
      第四步：循环结束后，buf 里还有内容就收进 chunks

    面试会问：为什么 size=500、overlap=50？（答：按你文档的段落长度分布定的，不是拍脑袋）
    """
    # 第一步：按行拆段落，去掉空行和首尾空白
    paragraphs = [p.strip() for p in text.splitlines() if p.strip()]

    chunks: list[str] = []
    buf = ""

    for p in paragraphs:
        # 超长段落（比一块还大）：先把它切碎，当成多个"段落"处理
        while len(p) > size:
            head, p = p[:size], p[size:]
            if buf:
                chunks.append(buf)
                buf = ""
            chunks.append(head)

        if not buf:
            buf = p
        elif len(buf) + 1 + len(p) <= size:
            buf = buf + "\n" + p          # 还装得下，继续拼
        else:
            chunks.append(buf)            # 装不下了，收块
            tail = buf[-overlap:] if overlap > 0 else ""
            buf = tail + "\n" + p if tail else p   # 带上一块尾巴，保证重叠

    if buf:
        chunks.append(buf)

    # 清理：去空白、丢空块
    return [c.strip() for c in chunks if c.strip()]

# ---------------------------------------------------------------- 自测，不用改
def main() -> None:
    text = SAMPLE.read_text(encoding="utf-8")
    chunks = chunk_text(text)

    print(f"原文 {len(text)} 字 → 切成 {len(chunks)} 块\n")
    total = 0
    for i, c in enumerate(chunks, 1):
        total += len(c)
        head = c[:50].replace("\n", " ")
        print(f"[第 {i} 块] {len(c)} 字：{head}…")
    print(f"\n合计 {total} 字（原文 {len(text)} 字；有重叠所以会略多）")

    assert len(chunks) >= 2, "至少该切出 2 块，检查一下实现"
    assert all(len(c) <= 550 for c in chunks), "有块超过 550 字，size+overlap 没控制住"
    assert all(c.strip() == c for c in chunks), "块首尾有空白没去掉"
    print("\n[通过] 三个基本检查都过了")


if __name__ == "__main__":
    main()
