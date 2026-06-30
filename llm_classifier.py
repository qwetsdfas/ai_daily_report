import os
import re
import time
from functools import lru_cache
from typing import Iterable, List, Sequence

import requests


LLM_URL = os.getenv("LLM_URL", "http://localhost:11434/api/generate")
MODEL = os.getenv("DISPATCH_MODEL", "qwen3.6:35b")
TIMEOUT = int(os.getenv("LLM_TIMEOUT", "90"))
DIRECT_SCORE_THRESHOLD = float(os.getenv("DIRECT_SCORE_THRESHOLD", "0.90"))
VOTE_SCORE_THRESHOLD = float(os.getenv("VOTE_SCORE_THRESHOLD", "0.76"))

_SESSION = requests.Session()
_CACHE = {}

_REMOVE_PREFIX = re.compile(r"^(处理部门|部门|答案)[:：]\s*")
_PUNCT = str.maketrans({"。": "", "，": "", ",": "", "\n": "", "\r": "", "\t": ""})


def clean_department(text):
    """清洗大模型输出，只保留部门名称。"""
    if not text:
        return "未知部门"
    text = str(text).strip()
    text = _REMOVE_PREFIX.sub("", text)
    for w in ("应该是", "可能是", "建议由", "办理"):
        text = text.replace(w, "")
    text = text.translate(_PUNCT).strip()
    # 模型偶尔输出“A或B”“A/B”，取第一个，避免下游多部门。
    text = re.split(r"[；;、/]|或", text)[0].strip()
    return text if text else "未知部门"


def _case_cache_key(text: str, cases: Sequence[dict]) -> tuple:
    compact_cases = tuple(
        (
            str(c.get("text", ""))[:120],
            str(c.get("dept", "")),
            round(float(c.get("score", 0) or 0), 4),
        )
        for c in cases[:5]
    )
    return str(text), compact_cases


def _direct_by_similarity(cases: Sequence[dict]):
    if not cases:
        return None
    top = cases[0]
    top_dept = str(top.get("dept", "")).strip()
    top_score = float(top.get("score", 0) or 0)
    second_score = float(cases[1].get("score", 0) or 0) if len(cases) > 1 else 0.0

    # 高相似且与第二名有差距：直接返回，跳过 LLM。
    if top_dept and top_score >= DIRECT_SCORE_THRESHOLD and top_score - second_score >= 0.025:
        return top_dept

    # Top3 部门加权投票：同一部门在相似案例中反复出现，也可直接返回。
    weights = {}
    for c in cases[:5]:
        dept = str(c.get("dept", "")).strip()
        score = float(c.get("score", 0) or 0)
        if not dept or score < VOTE_SCORE_THRESHOLD:
            continue
        weights[dept] = weights.get(dept, 0.0) + score
    if weights:
        ranked = sorted(weights.items(), key=lambda x: x[1], reverse=True)
        best_dept, best_weight = ranked[0]
        second_weight = ranked[1][1] if len(ranked) > 1 else 0.0
        if best_weight >= second_weight * 1.18 and top_score >= VOTE_SCORE_THRESHOLD:
            return best_dept
    return None


def _build_prompt(text: str, cases: Sequence[dict]) -> str:
    case_str = "\n".join(
        f"{i + 1}. {c.get('text', '')} -> {c.get('dept', '')}"
        for i, c in enumerate(cases[:5])
    )
    return f"""你是政府12345热线智能派单系统。请根据历史案例，为诉求选择唯一承办部门。

规则：只输出一个部门名称，不解释，不输出多个部门。

历史案例：
{case_str}

诉求：
{text}

部门名称："""


def _call_llm(prompt: str) -> str:
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "keep_alive": "30m",
        "options": {
            "temperature": 0,
            "num_predict": 24,
            "num_ctx": 2048,
        },
    }
    r = _SESSION.post(LLM_URL, json=payload, timeout=TIMEOUT)
    r.raise_for_status()
    data = r.json()
    if "response" not in data:
        raise RuntimeError(f"Ollama返回异常: {data}")
    return clean_department(data["response"])


def classify_department(text, cases):
    """派单分类。

    先用相似度和部门投票做确定性直返；只有不确定时才调用本地大模型。
    """
    if not cases:
        return "未知部门"

    cases = list(cases)[:5]
    direct = _direct_by_similarity(cases)
    if direct:
        return direct

    key = _case_cache_key(text, cases)
    if key in _CACHE:
        return _CACHE[key]

    prompt = _build_prompt(str(text), cases)
    last_error = None
    for retry in range(2):
        try:
            dept = _call_llm(prompt)
            _CACHE[key] = dept
            return dept
        except requests.exceptions.Timeout as e:
            last_error = e
            print(f"LLM超时，第{retry + 1}次重试")
        except requests.exceptions.ConnectionError as e:
            print("Ollama连接失败:", e)
            break
        except Exception as e:
            last_error = e
            print("LLM异常:", repr(e))
        time.sleep(1)

    return "未知部门（LLM调用失败）"


def classify_department_batch(texts: Iterable[str], cases_list: Iterable[Sequence[dict]]) -> List[str]:
    """批量派单接口，便于 app/evaluate_dispatch 调用。

    目前仍按需逐条调用 LLM，但确定性直返和缓存会显著减少实际 LLM 次数。
    """
    return [classify_department(text, cases) for text, cases in zip(texts, cases_list)]
