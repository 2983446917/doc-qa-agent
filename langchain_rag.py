"""langchain_rag.py —— 用 LangChain 重写同一套 RAG（与手写版 docqa.py 对照）。

同一个目标：文档问答 + 答案带出处 + 文档里没有就拒答。
区别只在**用谁的组件**。左边是手写版，右边是 LangChain：

    手写版 (docqa.py/search.py/chunk.py)        这一版 (langchain_rag.py)
    ----------------------------------------    ------------------------------------
    裸字符串块                                   Document(page_content + metadata)
    split_by_paragraph / chunk_text              RecursiveCharacterTextSplitter
    手搓 TF-IDF 字典向量                         自定义 Embeddings → 稠密向量
    8 个块线性扫                                  InMemoryVectorStore（余弦）
    search() 返回元组                            BaseRetriever 子类，返回 Document
    f-string 拼 prompt                            ChatPromptTemplate
    requests.post 调接口                          ChatOpenAI（OpenAI 兼容协议）
    字符串拼接答案                                LCEL: prompt | llm | StrOutputParser

**三个刻意的保留**（和手写版对齐，这样才能公平对比、才知道差异从哪来）：
  1. 分词仍然用 search.py 的 tokenize()（字符 bigram）—— 换框架不换分词，否则分数不可比；
  2. system prompt 直接 import docqa.SYSTEM_PROMPT —— 判分口径必须一致；
  3. temperature=0 + 关闭思考模式 —— 评测要可复现。

**一个必须说明的坑**（面试会问"LangChain 不是自带阈值检索吗"）：
  LangChain 的 retriever 有 search_type="similarity_score_threshold"，理论上就是我要的
  "低于阈值不返回"。但 InMemoryVectorStore 在 langchain-core 1.9 里没实现
  `_select_relevance_score_fn`，调用它会抛 NotImplementedError（我实测过）。
  所以阈值判断我写在自己的 BaseRetriever 子类里 —— 框架不是万能的，该自己写的还得自己写。

跑：
    run langchain_rag.py "为什么要切块"
    run langchain_rag.py "今天西安天气怎么样"            ← 应该拒答
    run langchain_rag.py --selftest                      ← 和手写版对分数，不调模型
    run langchain_rag.py "问题" --splitter recursive --chunk-size 250 --chunk-overlap 50
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnablePassthrough
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

# 复用项目的另外两个模块：分词 + 提示词 + 计费 + 读 Key
from docqa import REFUSE_ANSWER, REFUSE_THRESHOLD, SYSTEM_PROMPT
from llm import MODEL, estimate_cost, load_api_key
from search import tokenize

SAMPLE = Path(__file__).with_name("sample文档.txt")

# DeepSeek 走 OpenAI 兼容协议，SDK 要的是 /v1 结尾的 base_url
# （手写版 llm.py 用的是 https://api.deepseek.com，两个都能通，别混着抄）
DEEPSEEK_OPENAI_BASE = "https://api.deepseek.com/v1"


# ============================================================== 1. Embeddings
class TfidfEmbeddings(Embeddings):
    """把 TF-IDF 的稀疏权重投影成稠密向量，好塞进 LangChain 的 VectorStore。

    为什么非要这样：LangChain 的 VectorStore / Retriever 只认
    「文本 → 定长 float 列表」的 Embeddings 接口。而 DeepSeek 没有 embedding 接口，
    我也不想为了跑通链路再申请一个第三方 key。

    做法：先在自己的语料上拟合词表 + idf（fit），再按词表顺序摊平成一维列表，
    没出现的 token 补 0。语义和手写版 search.py 完全一致，只是从 {词: 权重} 变成 [权重, ...]。

    这就是"稀疏向量 vs 稠密向量"的区别：TF-IDF 的维度 = 词表大小（几百），
    绝大多数是 0；真正的 embedding 是 768/1024 维、每一维都有值、且**语义相近的文本向量也相近**。
    """

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}      # token -> 第几维
        self.idf: dict[str, float] = {}      # token -> 权重系数
        self._fitted = False

    def fit(self, texts: Sequence[str]) -> "TfidfEmbeddings":
        """在语料上统计词表和 idf。必须在使用前调一次（idf 依赖整个语料）。"""
        counters = [Counter(tokenize(t)) for t in texts]
        n = len(texts)
        df: Counter = Counter()
        for c in counters:
            for tok in set(c):               # 同一块里出现多次，只算 1 块
                df[tok] += 1
        self.vocab = {tok: i for i, tok in enumerate(sorted(df))}
        # 和 search.py 同一个平滑公式，保证分数可比
        self.idf = {tok: math.log((n + 1) / (d + 1)) + 1 for tok, d in df.items()}
        self._fitted = True
        return self

    def _to_vector(self, text: str) -> list[float]:
        if not self._fitted:
            raise RuntimeError("先调 fit(语料) 再 embed，否则 idf 是空的")
        vec = [0.0] * len(self.vocab)
        counter = Counter(tok for tok in tokenize(text) if tok in self.vocab)
        total = sum(counter.values()) or 1
        for tok, cnt in counter.items():
            vec[self.vocab[tok]] = (cnt / total) * self.idf[tok]
        return vec

    # LangChain 的两个必实现方法
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._to_vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._to_vector(text)


# ============================================================== 2. 读文档
def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def pdf_to_documents(path: Path) -> list[Document]:
    """PDF → 每页一个 Document，metadata 里带页码。

    没有用 LangChain 的 PyPDFLoader：那东西在 langchain-community 里，为这一个函数
    多引一个几百 MB 的包不值当。行为是一样的：它也是 pypdf 抽文字 + metadata={"page": n}。
    扫描件（图片型 PDF）没有文字层，抽出来是空字符串 —— 上层会提示换文件。
    """
    reader = PdfReader(str(path))
    docs = []
    for i, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()
        if text:
            docs.append(Document(page_content=text, metadata={"source": path.name, "page": i}))
    return docs


def split_text(text: str, source: str, mode: str = "paragraph",
               size: int = 250, overlap: int = 50) -> list[Document]:
    """纯文本 → Document 列表。两种切法，和手写版一一对应。

    paragraph：一行一段，段落是完整语义单元（手写版 split_by_paragraph）
    recursive：LangChain 的递归切分，先按空行、再按句号/分号/逗号逐级退让
               —— 它比"按字数硬切"聪明的地方就在这个 separators 顺序上
    """
    if mode == "paragraph":
        parts = [p.strip() for p in text.splitlines() if p.strip()]
    else:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=size,
            chunk_overlap=overlap,
            length_function=len,                       # 按"字"数，不按 token（DeepSeek 分词器和 tiktoken 不同）
            separators=["\n\n", "\n", "。", "；", "！", "？", "，", " ", ""],
        )
        parts = [p.strip() for p in splitter.split_text(text) if p.strip()]

    return [
        Document(page_content=p, metadata={"source": source, "chunk": i})
        for i, p in enumerate(parts, 1)
    ]


def load_documents(path: Path, mode: str, size: int, overlap: int) -> list[Document]:
    if path.suffix.lower() == ".pdf":
        pages = pdf_to_documents(path)
        if mode == "paragraph":
            return pages
        # PDF 抽出来常是连续文本（一行到底），先按页切，再进递归切分
        docs: list[Document] = []
        for page in pages:
            docs.extend(split_text(page.page_content, page.metadata["source"], mode, size, overlap))
        # 每页的 chunk 编号都从 1 开始，全局要重排，否则出处会显示成"第 1 段"出现在好几页
        for i, doc in enumerate(docs, 1):
            doc.metadata["chunk"] = i
        return docs
    return split_text(read_text(path), path.name, mode, size, overlap)


# ============================================================== 3. 向量库 + 检索器
class ThresholdRetriever(BaseRetriever):
    """带拒答阈值的检索器：只返回相似度 >= threshold 的块，全都不够就返回空列表。

    LangChain 自带的 search_type="similarity_score_threshold" 在 InMemoryVectorStore 上
    会抛 NotImplementedError（见文件头说明），所以自己写一个 30 行的子类。
    """

    store: InMemoryVectorStore
    k: int = 3
    score_threshold: float = REFUSE_THRESHOLD

    def _get_relevant_documents(self, query: str, *, run_manager: Any = None) -> list[Document]:
        pairs = self.store.similarity_search_with_score(query, k=self.k)
        # 注意：InMemoryVectorStore 返回的是**余弦相似度**（越大越像），不是距离。
        # 这点必须实测确认 —— 距离和相似度方向相反，反了就是"越不像越返回"。
        return [
            Document(
                page_content=doc.page_content,
                metadata={**doc.metadata, "score": round(float(score), 3)},
            )
            for doc, score in pairs
            if score >= self.score_threshold
        ]


def build_store(docs: list[Document]) -> InMemoryVectorStore:
    """建索引：先拟合 TF-IDF，再灌进向量库。"""
    embeddings = TfidfEmbeddings().fit([d.page_content for d in docs])
    store = InMemoryVectorStore(embedding=embeddings)
    store.add_documents(docs)
    return store


# ============================================================== 4. 生成
def build_llm() -> ChatOpenAI:
    """DeepSeek 的 LangChain 客户端。

    三个参数容易踩坑：
      base_url   要 /v1 结尾（OpenAI 协议路径是 /v1/chat/completions）
      extra_body DeepSeek 的 thinking 开关不是 OpenAI 标准字段，只能塞进 extra_body；
                 用 model_kwargs={"thinking": ...} 会被 openai SDK 拒掉（TypeError）
      temperature=0 评测要可复现（思考模式下 temperature 无效，所以必须同时关思考）
    """
    return ChatOpenAI(
        model=MODEL,
        api_key=load_api_key(),
        base_url=DEEPSEEK_OPENAI_BASE,
        temperature=0,
        timeout=60,
        max_retries=2,                                   # SDK 自带重试，替代手写版的指数退避
        extra_body={"thinking": {"type": "disabled"}},
    )


PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),                          # 和手写版同一段提示词
    # 这里刻意和 docqa.build_prompt() 拼出来的字符串**逐字一致**（没有多余的标题行），
    # 否则"换框架掉分"就说不清是框架的锅还是我把提示词改了。
    ("human", "{context}\n\n【问题】{question}"),
])


def format_docs(docs: list[Document]) -> str:
    """把检索到的块拼成【资料1】【资料2】...，编号要和答案里的 [n] 对得上。"""
    return "\n\n".join(f"【资料{i}】{d.page_content}" for i, d in enumerate(docs, 1))


def make_chain(llm: ChatOpenAI):
    """LCEL：prompt | llm | 取字符串。这就是 LangChain 最值钱的那行写法。"""
    return PROMPT | llm | StrOutputParser()


def make_answer_chain(llm: ChatOpenAI):
    """不带 StrOutputParser 的链：返回 AIMessage。

    为什么留两条：StrOutputParser 会把 AIMessage 拆成纯字符串，
    token 用量（usage_metadata）就跟着丢了 —— 想算钱就得留到最后再拆。
    这是 LCEL 里一个真实的取舍，不是写法好看不好看的问题。
    """
    return PROMPT | llm


def cost_of(message: Any) -> float:
    """从 AIMessage 的 usage_metadata 里算钱。"""
    usage = getattr(message, "usage_metadata", None) or {}
    return estimate_cost({
        "prompt_tokens": usage.get("input_tokens", 0),
        "completion_tokens": usage.get("output_tokens", 0),
    })


# ============================================================== 5. 一次问答
class DocQA:
    """把 store / retriever / chain 打包，CLI 和评测脚本共用。"""

    def __init__(self, docs: list[Document], *, top_k: int = 3,
                 threshold: float = REFUSE_THRESHOLD, splitter: str = "paragraph"):
        self.docs = docs
        self.splitter = splitter
        self.top_k = top_k
        self.threshold = threshold
        self.store = build_store(docs)
        self.retriever = ThresholdRetriever(store=self.store, k=top_k, score_threshold=threshold)
        self.llm = build_llm()
        self.answer_chain = make_answer_chain(self.llm)   # 给 answer() 用，要拿 usage 算钱
        self.text_chain = make_chain(self.llm)            # 给 answer_lcel() 用，只要文本

    def answer(self, question: str) -> dict:
        t0 = time.perf_counter()
        docs = self.retriever.invoke(question)           # 闸门在这一步就生效了

        if not docs:
            # 拒答时也要把"最高分是多少"记下来，否则日志里看不出"差一点就答了"
            pairs = self.store.similarity_search_with_score(question, k=1)
            return {
                "question": question,
                "answer": REFUSE_ANSWER,
                "refused": True,
                "top_score": round(float(pairs[0][1]), 3) if pairs else 0.0,
                "sources": [],
                "latency": 0.0,
                "cost": 0.0,
                "mode": self.splitter,
            }

        message = self.answer_chain.invoke({"context": format_docs(docs), "question": question})
        text = message.content.strip()
        latency = time.perf_counter() - t0
        return {
            "question": question,
            "answer": text,
            "refused": "没有提到" in text or "未提及" in text or "没有找到" in text,
            "top_score": docs[0].metadata.get("score", 0.0),
            "sources": [
                {
                    "n": i,
                    "chunk": d.metadata.get("chunk") or d.metadata.get("page"),
                    "score": d.metadata.get("score", 0.0),
                    "preview": d.page_content[:80].replace("\n", " "),
                }
                for i, d in enumerate(docs, 1)
            ],
            "latency": round(latency, 2),
            "cost": round(cost_of(message), 6),
            "mode": self.splitter,
        }

    def answer_lcel(self, question: str) -> str:
        """不设闸门的"教科书写法"：检索器直接接进链里。

        这条链**没有阈值闸门** —— 它一定会带着（可能不相关的）3 段去调模型。
        放它在这里是为了对比：LangChain 让链路更短，但"该不该答"这一步它替不了你
        （下面这题能答对，是靠 system prompt 里"没有就说没有"那道保险兜住的）。
        """
        plain_retriever = self.store.as_retriever(search_kwargs={"k": self.top_k})
        rag_chain = (
            {"context": plain_retriever | format_docs, "question": RunnablePassthrough()}
            | self.text_chain
        )
        return rag_chain.invoke(question)


# ============================================================== 6. 自检：和手写版对分数
def selftest() -> None:
    """不调模型、不花钱：同一份文档、同一套分词，两个实现的检索分数必须一致。

    这一步证明"换框架没换语义"。差了就说明我在某处改了 tf/idf/向量化方式。
    """
    from search import build_index, search

    text = read_text(SAMPLE)
    docs = load_documents(SAMPLE, "paragraph", 250, 50)
    store = build_store(docs)

    index = build_index([d.page_content for d in docs])
    assert len(index["chunks"]) == len(docs), "两边的块数不一样，先查切块"

    queries = ["为什么要切块", "余弦相似度怎么算的", "今天西安天气怎么样"]
    max_diff = 0.0
    for q in queries:
        ours = [(d.metadata["score"], d.page_content) for d in
                ThresholdRetriever(store=store, k=3, score_threshold=0.0).invoke(q)]
        theirs = [(round(s, 3), c) for s, _i, c in search(q, index, top_k=3)]
        for (a, ta), (b, tb) in zip(ours, theirs):
            assert ta == tb, "同一名次的块内容不一样"
            max_diff = max(max_diff, abs(a - b))
        print(f"  {q:<12} 两版分数：{[f'{a:.3f}' for a, _ in ours]} vs {[f'{b:.3f}' for b, _ in theirs]}")

    assert max_diff < 0.001, f"两版检索分数差太多（{max_diff:.4f}），语义被改动了"
    print(f"\n  最大差值 {max_diff:.6f} < 0.001")
    print(f"[通过] LangChain 版和手写版检索结果一致（{len(docs)} 块 / {len(store.embedding.vocab)} 维）")


# ============================================================== 7. 命令行
def main() -> int:
    ap = argparse.ArgumentParser(description="文档问答（LangChain 版）")
    ap.add_argument("question", nargs="*", help="你的问题")
    ap.add_argument("--file", default=None, help="doc-qa-agent 目录下的其它文档（.txt/.md/.pdf）")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--threshold", type=float, default=REFUSE_THRESHOLD)
    ap.add_argument("--splitter", choices=["paragraph", "recursive"], default="paragraph")
    ap.add_argument("--chunk-size", type=int, default=250)
    ap.add_argument("--chunk-overlap", type=int, default=50)
    ap.add_argument("--no-gate", action="store_true", help="走纯 LCEL 链，不拒答（对照用）")
    ap.add_argument("--selftest", action="store_true", help="和手写版对分数，不调模型")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return 0

    question = " ".join(args.question).strip()
    if not question:
        print('用法：run langchain_rag.py "你的问题"')
        return 1

    path = SAMPLE if not args.file else SAMPLE.with_name(args.file)
    docs = load_documents(path, args.splitter, args.chunk_size, args.chunk_overlap)
    engine = DocQA(docs, top_k=args.top_k, threshold=args.threshold, splitter=args.splitter)

    if args.no_gate:
        print(f"检索：{len(docs)} 块｜splitter={args.splitter}｜无拒答闸门（纯 LCEL）")
        print(f"\n回答：{engine.answer_lcel(question)}")
        return 0

    result = engine.answer(question)
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
        return 0

    print("=" * 60)
    print(f"问题：{question}")
    print(f"检索：最高相似度 {result['top_score']}（阈值 {args.threshold}）｜"
          f"{len(docs)} 块｜splitter={args.splitter}")
    print("=" * 60)
    print(f"\n回答：{result['answer']}\n")
    if result["sources"]:
        print("出处：")
        for s in result["sources"]:
            where = f"第 {s['chunk']} 段" if args.splitter == "paragraph" else f"第 {s['chunk']} 页/块"
            print(f"  [{s['n']}] {where}（相似度 {s['score']}）：{s['preview']}…")
    else:
        print("出处：（检索未命中，已直接拒答，没有调用模型）")
    print(f"\n耗时 {result['latency']}s｜本次花费约 ¥{result['cost']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
