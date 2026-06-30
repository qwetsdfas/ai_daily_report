# 12345 平台代码运行时间优化说明

## 替换方式

把本目录下的文件复制到项目根目录，覆盖原来的同名文件：

- `rag_engine.py`
- `llm_classifier.py`
- `qa_rag_engine.py`
- `qa_service.py`
- `cache.py`
- `evaluate_dispatch.py`
- `app.py`

建议先备份原项目，再覆盖。

## 主要优化点

1. **RAG 检索改为 FAISS + 批量检索**
   - 原代码每条诉求都单独 `encode`，再用 `cosine_similarity` 和全量排序。
   - 新代码预先归一化向量，使用 `faiss.IndexFlatIP` 检索。
   - 批量派单时使用 `batch_search` 一次性编码多条诉求。

2. **向量缓存落盘**
   - 历史工单、政策库、案例库向量会缓存在 `vector_cache/`。
   - Excel 文件不变时，下次启动不用重新编码全部文本。

3. **Embedding 模型只加载一次**
   - 原 QA RAG 中 policy 和 cases 各加载一次模型。
   - 新代码使用类级别单例，进程内只加载一次。

4. **减少大模型调用次数**
   - 高相似度案例直接返回部门。
   - Top5 案例中同部门高分聚合明显时直接返回。
   - 只有不确定的诉求才调用 35B 大模型。

5. **修复 QA 派单 score 丢失问题**
   - 原 `qa_service.py` 传给分类器时只传了 `text/dept`，导致分类器里的高相似度直返无法触发。
   - 新代码保留 `score`。

6. **Flask 启动更快**
   - 原 `app.py` 在模块导入时就初始化派单 RAG。
   - 新代码改为第一次调用 `/dispatch` 时懒加载。

## 可调参数

可通过环境变量调节：

```bash
export EMBEDDING_MODEL_PATH=/home/star/Downloads/ai_daily_report/bge-small-zh
export VECTOR_CACHE_DIR=vector_cache
export LLM_URL=http://localhost:11434/api/generate
export DISPATCH_MODEL=qwen3.6:35b
export QA_MODEL=qwen3.6:35b
export DIRECT_SCORE_THRESHOLD=0.90
export VOTE_SCORE_THRESHOLD=0.76
export LLM_TIMEOUT=90
```

如果追求准确率，建议把 `DIRECT_SCORE_THRESHOLD` 调高到 `0.92` 或 `0.94`；如果追求速度，可以保持 `0.90`，但需要用你的测试集复测准确率。
