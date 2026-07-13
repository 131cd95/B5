# 个人模块 README — B5 记忆文档存储与查找

> 负责人：姬峰屹 / 20235848
> 模块：B5 — Memory Document Storage & Lookup
> 项目：B 方向 Agent 智能体系统（B1–B5 联调）
> 源码仓库：https://github.com/131cd95/B5

---

## 1. 模块概述

### 1.1 模块名称

`b5_memory.py` — 记忆文档存储与查找模块

### 1.2 模块说明

B5 是 Agent 系统的**记忆系统**，不调用 LLM（基础版），不执行工具。它在两个阶段被 B1 调用：

- **STAGE 1 — 任务启动前**（查找）：根据用户指定的 memory_id 或关键词 query，从本地记忆库中检索相关历史记忆，返回给 B1 注入 messages，作为 LLM 的上下文参考。
- **STAGE 3 — 任务结束后**（保存）：将本轮对话的完整 messages、trace 和 final_answer 归档为 Markdown 记忆文档，并更新 `memory_index.json` 索引，供后续任务检索复用。

```text
没有 B5 → Agent 每次运行都是孤立的，不记得之前做过什么。
有 B5   → Agent 可以积累全局知识（如项目规范）和对话经验（如成功工具组合）。
```

### 1.3 完成情况概览

| 类型 | 完成情况 |
|---|---|
| 基础要求 | ID 精确查找 + 全局记忆自动注入 + 记忆保存（conversation / global） |
| 进阶要求 | 关键词检索排序 top-k（jieba + TF-IDF）+ LLM 驱动对话摘要（Qwen3.5-4B） |
| 可独立运行的演示 | `--search_mode keyword` / `--save_type` 两种入口均可独立命令行运行 |
| 与团队系统集成情况 | 通过 B1 的 `load_memory()` / `save_memory()` 接口调用，full_demo 联调通过 |

---

## 2. 环境、模型与数据依赖

### 2.1 运行环境

| 项目 | 要求 |
|---|---|
| Python 版本 | 3.10 |
| 必要依赖 | PyYAML, jieba, scikit-learn（基础版仅需 PyYAML） |
| 是否需要模型 | 仅 LLM 摘要需要 Qwen3.5-4B，其余功能不需要 |
| 是否需要 GPU | 仅 LLM 摘要需要，其余功能不需要 |
| 是否需要外部数据集 | 不需要 |

### 2.2 模型依赖

| 模型 | 来源 | 项目内相对路径 | 用途 |
|---|---|---|---|
| Qwen3.5-4B | `/root/siton-pub/production_practice/CS/assignment_B/Qwen3.5-4B` | `../Qwen3.5-4B`（由 model.yaml 指定） | LLM 摘要生成 |
| jieba 词典 | pip 安装后自动下载 | — | 中文分词 |

### 2.3 数据集或样例数据依赖

| 数据或文件 | 来源 | 项目内相对路径 | 用途 |
|---|---|---|---|
| memory_index.json | 项目自带 | `memory/memory_index.json` | 记忆元信息索引 |
| 样例 .md 记忆文档 | 项目自带 | `memory/global/`, `memory/conversations/` | 查找功能测试 |
| memory_save_input.json | 项目自带 | `data/memory_inputs/` | 保存功能测试 |

### 2.4 安装步骤

```bash
conda activate agent
cd ~/siton-tmp/assignment_B/agent

# 基础版（仅 ID 查找 + 保存）
pip install PyYAML

# 进阶版（含关键词检索 + LLM 摘要）
pip install jieba scikit-learn
# LLM 摘要的 torch / transformers 已在 requirements.txt 中
```

---

## 3. 文件结构与接口边界

### 3.1 文件结构

```text
agent/
├── code/
│   └── b5_memory.py         # B5 主脚本（核心代码）
├── configs/
│   ├── memory.yaml           # 记忆系统配置
│   └── model.yaml            # 模型配置（LLM 摘要用）
├── data/
│   └── memory_inputs/        # 保存功能的输入样例
├── memory/
│   ├── memory_index.json     # 记忆索引
│   ├── global/               # 全局记忆文档（*.md）
│   └── conversations/        # 对话记忆文档（*.md）
└── outputs/
    └── B5_keyword/           # 运行时输出目录
```

### 3.2 接口边界

| 类型 | 来源 / 去向 | 数据格式 | 说明 |
|---|---|---|---|
| 输入：查找 | B1 调用 `load_memory()` 或 CLI `--select_memory_ids` | `list[str]` + `bool` | 指定记忆 ID + 是否加载全局记忆 |
| 输入：关键词 | CLI `--search_mode keyword --query "..."` | `str` | 用户输入的自然语言查询 |
| 输入：保存 | B1 调用 `save_memory()` 或 CLI `--save_input_path` | JSON 文件路径 | messages + trace + answer 的文件路径 |
| 输出：查找 | B1 / CLI → `selected_memory.json` | JSON | 查到的记忆文档内容、分数、截断状态 |
| 输出：保存 | B1 / CLI → `saved_memory.json` + `.md` + 更新索引 | JSON + Markdown | 新记忆文档 + 索引更新 |
| 输出：日志 | 所有操作 | JSONL | `memory_log.jsonl` 追加记录每次操作 |
| 输出：LLM 摘要 | 保存时自动生成 | 字符串 | 600 字以内的中文自然语言摘要 |

---

## 4. 基础要求实现与演示

### 4.1 基础功能说明

基础版实现 B5 的核心能力：**记忆查找**和**记忆保存**。

**查找**：读取 `memory.yaml` 配置和 `memory_index.json` 索引，根据用户指定的 `selected_memory_ids` 和 `use_global_memory` 开关，从 `memory/` 目录读取对应的 Markdown 文档，按 `max_memory_chars` 预算截断后以结构化 JSON 返回。

**保存**：接收 `conversation_id`、`messages_path`、`trace_path`、`answer_path`，自动生成 `memory_id`、标题和摘要，保存为 Markdown 记忆文档，并更新 `memory_index.json` 索引。

### 4.2 基础功能实现路径

| 文件 / 函数 / 脚本 | 作用 |
|---|---|
| `_memory_paths()` | 解析 memory.yaml，校验必填字段，返回所有路径和 max_chars |
| `_read_index()` | 读取 memory_index.json，空文件返回空字典 |
| `load_memory()` | 按 ID + 全局记忆加载文档，截断并返回 |
| `save_memory()` | 接收 B1/CLI 传入的数据，生成 .md 记忆文档并更新索引 |
| `_safe_conversation_id()` | 校验 conversation_id 仅含合法字符 |

```text
[memory_index.json] → _read_index() → load_memory() → selected_memory.json
[save_input.json]   → save_memory() → .md + index 更新 → saved_memory.json
```

### 4.3 基础功能输入格式与样例

| 字段 / 输入文件 | 类型 / 格式 | 是否必需 | 说明 |
|---|---|---|---|
| `--config` | 文件路径 | 是 | memory.yaml 路径 |
| `--select_memory_ids` | `str 列表` | 否 | 要查找的记忆 ID |
| `--use_global_memory` | `bool` | 否 | 是否自动加载全局记忆 |
| `--save_type` | `conversation \| global` | 保存时必须 | 记忆类型 |
| `--save_input_path` | 文件路径 | 保存时必须 | 指向 JSON，内含 messages/trace/answer 路径 |

### 4.4 基础功能演示命令

**ID 查找**：

```bash
cd ~/siton-tmp/assignment_B/agent/code
python b5_memory.py --config ../configs/memory.yaml \
    --select_memory_ids mem_conversation_conv_000 \
    --use_global_memory true --query "test" --outdir ../outputs/B5_memory
```

**保存对话记忆**：

```bash
cd ~/siton-tmp/assignment_B/agent
python code/b5_memory.py --config configs/memory.yaml \
    --save_type conversation \
    --save_input_path data/memory_inputs/memory_save_input.json \
    --outdir outputs/B5_memory
```

观察点：
- `selected_memory.json` 包含全局记忆 + 指定记忆，总字符数 ≤ max_memory_chars
- `saved_memory.json` 返回新生成的 memory_id 和文件路径
- `memory_index.json` 新增条目
- `memory/conversations/` 下出现新 `.md` 文档

### 4.5 基础功能输出格式

| 输出文件 / 返回字段 | 格式 | 说明 |
|---|---|---|
| `selected_memory.json` | JSON | status, query, selected_memory_docs, total_chars, truncated, errors |
| `saved_memory.json` | JSON | memory_id, memory_type, title, summary, path, index_path |
| `*.md` | Markdown | 包含 Final Answer + Messages JSON + Trace JSON |
| `memory_log.jsonl` | JSONL | 每行一条操作记录（timestamp + operation + status） |

### 4.6 基础功能结果截图

![ID 查找结果](docs/images/old search.png)

![保存记忆结果](docs/images/save.png)

---

## 5. 进阶要求实现与演示

### 5.1 选择的进阶要求

| 进阶要求 | 是否完成 | 对应文件 / 函数 | 简要说明 |
|---|---|---|---|
| 关键词检索排序 + top-k | 是 | `_keyword_search_memory()` | jieba 分词 + TF-IDF 向量化 + 余弦相似度排序 |
| LLM 驱动对话摘要 | 是 | `_llm_summarize()` | 保存时自动加载 Qwen3.5-4B 生成中文摘要 |

### 5.2 进阶功能 1：关键词检索排序 + top-k

#### 功能说明

原有 `load_memory()` 仅支持按 memory_id 精确查找——用户必须记住 ID 才能用。本功能引入 TF-IDF 关键词检索：用户输入自然语言 query，系统对所有记忆文档做中文分词和向量化，按余弦相似度排序返回 top-k 最相关文档，每篇文档独立分配字符预算（`max_chars / top_k`，最少 200 字），防止大文档独吞。

对团队系统的帮助：用户不需要知道有哪些记忆、不需要记 ID，直接描述问题就能找到相关历史信息。

#### 实现路径

| 文件 / 函数 / 脚本 | 作用 |
|---|---|
| `_keyword_search_memory()` | 遍历 index，对 query 和文档做 TF-IDF + 余弦相似度排序 |
| `build_parser()` 中 `--search_mode keyword` | CLI 新增 keyword 模式入口 |
| `main()` 中 `elif args.search_mode == "keyword"` | 独立分支，不影响 ID 查找 |

```text
[query "Agent 模型"] → jieba 分词 → TF-IDF 向量 → 余弦相似度排序 → top-3 → per_doc_chars 截断 → selected_memory.json
```

#### 输入格式与样例

| 字段 / 输入文件 / 配置项 | 类型 / 格式 | 是否必需 | 说明 |
|---|---|---|---|
| `--search_mode keyword` | `str` | 是 | 触发关键词检索 |
| `--query` | `str` | 是 | 检索关键词 |
| `--top_k` | `int` | 否（默认 5） | 返回前 k 篇 |

#### 演示命令

```bash
cd ~/siton-tmp/assignment_B/agent/code
python b5_memory.py --config ../configs/memory.yaml --search_mode keyword \
    --query "Agent 模型" --top_k 3 --outdir ../outputs/B5_keyword
cat ../outputs/B5_keyword/selected_memory.json
```

#### 输出格式

| 输出文件 / 返回字段 | 格式 | 说明 |
|---|---|---|
| `selected_memory.json` | JSON | 含 `search_mode: "keyword"`, `score` 字段，每篇独立截断 |

#### 示例图片

![关键词检索结果](docs/images/search.png)

### 5.3 进阶功能 2：LLM 驱动对话摘要

#### 功能说明

原有摘要只是 `answer[:200]`（从最终答案开头硬截 200 字符），丢失了用户提问、工具调用记录和对话流程复杂度。

本功能在保存记忆时自动加载本地 Qwen3.5-4B 模型，根据 messages（用户提问、工具调用）、trace（LLM 调用次数、工具回合数）和 final_answer 拼成摘要 prompt，要求模型以中文生成一段 200 字以内的自然语言摘要。模型输出经过 4 道正则清洗（过滤思考链），写入 `.md` 文档的 `## Conversation Summary` 区域和 `memory_index.json` 的 summary 字段。

对团队系统的帮助：记忆列表浏览时能直接看到"这次对话做了什么"，不需要打开完整 messages。

#### 实现路径

| 文件 / 函数 / 脚本 | 作用 |
|---|---|
| `_llm_summarize()` | 加载模型 → 构建 prompt → 推理 → 清洗 → 返回摘要 |
| `save_memory()` 中 `model_config` 参数 | 自动从 memory.yaml 同目录找 model.yaml |

```text
[messages + trace + answer] → 拼接 prompt → Qwen3.5-4B → 正则清洗 → 中文摘要 → .md + index
```

#### 演示命令

```bash
cd ~/siton-tmp/assignment_B/agent
python code/b5_memory.py --config configs/memory.yaml --save_type conversation \
    --save_input_path data/memory_inputs/memory_save_input.json --outdir outputs/B5_keyword

# 查看 LLM 生成的摘要
python -c "import json; d=json.load(open('outputs/B5_keyword/saved_memory.json')); print(d['summary'])"
```

![LLM 摘要结果](docs/images/odesave.png)

---

## 6. 与团队系统的集成说明

B5 被 B1 Agent Runtime 在两个阶段独占调用：

- **STAGE 1（任务启动前）**：`load_memory(selected_memory_ids, use_global_memory, query)` → 返回记忆文档列表 → B1 将内容拼入 HumanMessage
- **STAGE 3（任务结束后）**：`save_memory(conversation_id, save_type, messages_path, trace_path, answer_path)` → 返回 memory_id

调用方式为 Python 函数级调用（同进程、同 Conda 环境）。B5 不依赖 B2/B3/B4 运行，仅在 LLM 摘要时加载与 B4 共享的 Qwen3.5-4B 模型。

full_demo 联调命令：

```bash
cd ~/siton-tmp/assignment_B/agent/code
python run_full_demo.py --input ../data/runtime_input.json \
    --tools_config ../configs/tools.yaml \
    --memory_config ../configs/memory.yaml \
    --model_config ../configs/model.yaml \
    --llm_mode prompt_json --outdir ../outputs/full_demo
```

---

## 7. 已知问题与后续改进

| 问题 | 当前原因 | 后续改进 |
|---|---|---|
| TF-IDF 对纯英文 query + 中文文档匹配弱 | TF-IDF 基于字面重叠，中英文词汇不互通 | 接入向量检索（embedding 模型），语义匹配 |
| LLM 摘要首次加载模型耗时较长 | 每次保存都重新加载 Qwen3.5-4B | 复用 B4 的 `_MODEL_CACHE` 全局缓存 |
| ID 查找模式下大全局记忆挤占剩余指定记忆 | `remaining` 串行扣减策略 | 统一改为 `per_doc_chars` 均分策略 |
| 错误记忆无拦截机制 | B5 对内容无校验 | 保存前做基础事实一致性检查 / 标记置信度 |
