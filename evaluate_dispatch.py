import time

import pandas as pd

from llm_classifier import classify_department_batch
from rag_engine import RAGEngine


history_file = "2025年.xlsx"
test_file = r"/home/star/Downloads/智能分派_1.xlsx"

start = time.perf_counter()
rag = RAGEngine(history_file)
df = pd.read_excel(test_file, engine="openpyxl")

questions = df["诉求内容"].fillna("").astype(str).tolist()
true_departments = df["处理部门"].fillna("").astype(str).tolist()

# 批量向量检索：比 for 循环中逐条 encode 快很多。
cases_list = rag.batch_search(questions, top_k=5)
pred_departments = classify_department_batch(questions, cases_list)

results = []
correct = 0
for i, (question, true_department, predict_department, examples) in enumerate(
    zip(questions, true_departments, pred_departments, cases_list)
):
    ok = true_department in predict_department
    correct += int(ok)
    result = "正确" if ok else "错误"
    print(f"{i}: {result} | 真实:{true_department} | 预测:{predict_department}")
    results.append({
        "诉求内容": question,
        "真实部门": true_department,
        "预测部门": predict_department,
        "结果": result,
        "RAG最高相似度": examples[0]["score"] if examples else 0,
    })

total = len(df)
accuracy = correct / total if total else 0
elapsed = time.perf_counter() - start

print("======================")
print("测试数量:", total)
print("正确数量:", correct)
print("准确率:", f"{accuracy:.2%}")
print("耗时:", f"{elapsed:.2f}秒")

pd.DataFrame(results).to_excel("dispatch_test_result.xlsx", index=False)
