def build_prompt(question, results, history, dept=None):

    policy_text = "\n".join([f"政策：{r['text']}" for r in results["policy"]])
    case_text = "\n".join([f"案例：{r['text']}" for r in results["cases"]])

    # 只保留最近3轮
    history = history[-3:]

    history_text = "\n".join([
        f"问：{h['q']}\n答：{h['a']}"
        for h in history
    ])

    dept_text = f"建议由{dept}办理。" if dept else ""

    return f"""
你是政府12345热线工作人员,请规范答复群众咨询。

【要求】
- 使用正式政务语言
- 禁止口语表达
- 禁止编造
- 不确定必须写：建议咨询相关部门
- 优先依据政策，其次参考案例
- 输出必须为一段完整正式答复，不得分点
- 控制在200字以内

【历史对话】
{history_text}

【政策依据】
{policy_text}

【参考案例】
{case_text}

【当前问题】
{question}

【答复】
{dept_text}
"""