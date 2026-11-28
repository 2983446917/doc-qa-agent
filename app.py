"""app.py —— Streamlit 网页界面：上传文档 → 提问 → 答案 + 出处。

跑：
    run -m streamlit run app.py
然后浏览器打开 http://localhost:8501

设计说明：
  · 文档解析和索引构建都放在 st.cache_resource 里，同一个文件只处理一次
  · 检索命中的相似度低于阈值时直接拒答，不花 token（和 docqa.py 共用同一套逻辑）
  · 出处显示"第几段 + 相似度 + 原文前 80 字"，让用户能自己核对
"""

from pathlib import Path

import streamlit as st

from docqa import REFUSE_THRESHOLD, REFUSE_ANSWER, answer as run_answer
from search import build_index, split_by_paragraph

st.set_page_config(page_title="文档问答 DocQA", page_icon="📄", layout="centered")


# ---------------------------------------------------------------- 文档解析
def pdf_to_text(file_bytes: bytes) -> str:
    """从 PDF 里抽文字。扫描件没有文字层，抽出来是空的 —— 要提示用户。"""
    from pypdf import PdfReader
    import io

    reader = PdfReader(io.BytesIO(file_bytes))
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages)


def text_to_chunks(text: str) -> list[str]:
    """按段落切；如果整篇没有换行（比如 PDF 抽出来是连续文本），就按字数切。"""
    chunks = split_by_paragraph(text)
    if len(chunks) < 2:
        from chunk import chunk_text
        chunks = chunk_text(text, size=250, overlap=50)
    return chunks


@st.cache_resource(show_spinner=False)
def prepare(name: str, raw: bytes, is_pdf: bool) -> tuple[list[str], dict]:
    text = pdf_to_text(raw) if is_pdf else raw.decode("utf-8")
    chunks = text_to_chunks(text)
    return chunks, build_index(chunks)


# ---------------------------------------------------------------- 页面
st.title("📄 文档问答 DocQA")
st.caption(f"上传文档 → 提问 → 得到带出处的答案；相似度低于 {REFUSE_THRESHOLD} 时直接拒答")

with st.sidebar:
    st.header("① 上传文档")
    up = st.file_uploader("PDF 或 TXT", type=["pdf", "txt", "md"])
    st.divider()
    st.markdown("**② 提问**")
    st.caption("示例：为什么要切块？余弦相似度怎么算？")
    st.divider()
    top_k = st.slider("检索返回几段（top-k）", 1, 5, 3)
    st.caption("k 越大，参考资料越多；但也更容易混进无关内容。")

if not up:
    st.info("👈 先在左侧上传一份 PDF 或 TXT。想快速试试，可以上传项目里的 `sample文档.txt`。")
    st.stop()

name = up.name
is_pdf = name.lower().endswith(".pdf")

with st.spinner("正在解析文档、建索引…"):
    chunks, index = prepare(name, up.getvalue(), is_pdf)

if not chunks or not chunks[0].strip():
    st.error(
        "这份文档里没有抽到文字。最常见的原因：**它是扫描件（图片型 PDF）**，没有文字层。\n\n"
        "解决办法：换一份可以直接选中、复制文字的 PDF。"
    )
    st.stop()

st.success(f"已就绪：{len(chunks)} 个块，词表 {len(index['idf'])} 个 token")

question = st.text_input("你的问题", placeholder="例如：为什么要切块？")
if not question.strip():
    st.stop()

with st.spinner("检索中…"):
    result = run_answer(question, chunks, index, top_k=top_k)

if result["refused"]:
    st.warning(f"**{result['answer']}**\n\n（最高相似度 {result['top_score']}，低于阈值 {REFUSE_THRESHOLD}，已直接拒答，没有调用模型）")
else:
    st.markdown("### 回答")
    st.markdown(result["answer"])
    st.caption(f"最高相似度 {result['top_score']}｜耗时 {result['latency']}s｜约 ¥{result['cost']}")

with st.expander(f"查看出处（{len(result['sources'])} 段）"):
    if not result["sources"]:
        st.write("没有检索到相关段落。")
    for s in result["sources"]:
        st.markdown(f"**[{s['n']}] 第 {s['chunk']} 段**（相似度 {s['score']}）")
        st.caption(s["preview"] + "…")

st.divider()
st.caption("实现：TF-IDF + 余弦检索 → 只把 top-k 段交给模型 → 强制标注出处 + 无依据拒答")
