import os

import requests

from cache import get_cache, set_cache
from llm_classifier import classify_department
from qa_prompt import build_prompt
from qa_rag_engine import QARAGEngine
from session_memory import append_history, get_history


LLM_URL = os.getenv("LLM_URL", "http://localhost:11434/api/generate")
QA_MODEL = os.getenv("QA_MODEL", "qwen3.6:35b")
_SESSION = requests.Session()
rag = None


def get_rag():
    global rag
    if rag is None:
        print("初始化RAG引擎（只会执行一次）...")
        rag = QARAGEngine()
    return rag


def reload_rag():
    global rag
    rag = QARAGEngine()
    return {"msg": "知识库已更新"}


def is_reliable(results):
    scores = [r["score"] for r in results.get("policy", []) + results.get("cases", [])]
    return bool(scores) and max(scores) > 0.65


def ask_llm(prompt):
    try:
        res = _SESSION.post(
            LLM_URL,
            json={
                "model": QA_MODEL,
                "prompt": prompt,
                "stream": False,
                "keep_alive": "30m",
                "options": {
                    "temperature": 0,
                    "num_predict": 260,
                    "num_ctx": 4096,
                },
            },
            timeout=120,
        )
        res.raise_for_status()
        return res.json().get("response", "").strip()
    except requests.exceptions.RequestException as e:
        return f"【系统错误】无法连接大模型服务：{str(e)}"


def answer_question(question, session_id="default"):
    question = "" if question is None else str(question).strip()
    cache_key = f"qa:{session_id}:{question}"
    cached = get_cache(cache_key)
    if cached:
        return cached

    rag_engine = get_rag()
    results = rag_engine.search(question, top_k=3)

    if not is_reliable(results):
        result = {"answer": "暂无明确政策依据，建议咨询相关部门。", "department": None}
        set_cache(cache_key, result)
        return result

    history = get_history(session_id)

    # 关键修复：保留 score。原代码丢掉 score 后，classify_department 的高相似度直返永远不会触发。
    cases_for_classifier = [
        {"text": r["text"], "dept": r["dept"], "score": r["score"]}
        for r in results["cases"]
    ]
    dept = classify_department(question, cases_for_classifier)

    prompt = build_prompt(question, results, history, dept)
    answer = ask_llm(prompt)

    append_history(session_id, question, answer)
    result = {"answer": answer, "department": dept}
    set_cache(cache_key, result)
    return result
