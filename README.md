# 文档问答 Agent（DocQA）

> 上传一份 PDF，用中文提问，得到**带出处引用**的答案；文档里没有答案时，它应该说"不知道"，而不是编。

<!-- 状态：W2 开发中。下面的 TODO 在 12/04 之前全部填掉，否则不要投递。 -->

## 效果

<!-- TODO(12/03)：放 1 张截图 + 1 段 2 分钟录屏链接 -->

```
（截图待补）
```

## 快速开始

```bash
git clone https://github.com/<你的用户名>/doc-qa-agent.git
cd doc-qa-agent

python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

copy .env.example .env          # 然后填入你的 DEEPSEEK_API_KEY
streamlit run app.py
```

打开浏览器访问 `http://localhost:8501`。

## 架构

<!-- TODO(12/03)：把这张图改成你自己的实现细节 -->

```
PDF ──pypdf──> 文本 ──chunk.py──> 块（500 字 / 重叠 50）
                                      │
                                      ▼
                          向量化（embedding）→ 向量库
                                      │
用户问题 ──────────────────────────────┤
                                      ▼
                              检索 Top-3 相关块
                                      │
                                      ▼
                      DeepSeek：基于这些块回答 + 标注出处
```

## 设计决策（为什么这么做）

<!-- TODO(12/03)：这三条是面试官必问的，写你自己的真实理由，不要抄 -->

1. **切块 500 字 / 重叠 50**：为什么？______
2. **用向量检索，而不是关键词**：为什么？______
3. **文档里没有答案时要求拒答**：怎么实现的？______

## 评测

<!-- TODO(12/02 起填)：没有这一节，项目就只是"调库 demo" -->

| 指标 | 基线 | 优化后 |
|---|---|---|
| 20 条评测集通过率 | __% | __% |
| 无答案题（5 条）正确拒答 | __/5 | __/5 |
| 平均响应时间 | __ s | __ s |

评测集构成：10 条正常题 + 5 条边界题 + 5 条"文档里没有答案"题。
详细记录见 `eval_report.md`。

## 已知缺陷

<!-- TODO(12/03)：写 3 条真实的。承认局限比吹功能更让人信服 -->

1. ______
2. ______
3. ______

## 后续计划

- 混合检索（向量 + 关键词，解决精确术语查不到的问题）
- 支持多文件 / 多轮追问
- 缓存 embedding，降低重复调用的成本

## 目录结构

```
doc-qa-agent/
├─ app.py             # Streamlit 界面
├─ chunk.py           # 切块
├─ search.py          # 手写余弦检索
├─ docqa.py           # 命令行版
├─ eval.py            # 评测脚本
├─ llm.py             # DeepSeek 调用封装（超时/重试）
├─ sample文档.txt     # 演示用文档
└─ requirements.txt
```
