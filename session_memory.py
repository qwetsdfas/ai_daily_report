SESSION = {}

def get_history(session_id):
    return SESSION.get(session_id, [])

def append_history(session_id, question, answer):
    if session_id not in SESSION:
        SESSION[session_id] = []

    SESSION[session_id].append({
        "q": question,
        "a": answer
    })

    # 最多保留5轮
    SESSION[session_id] = SESSION[session_id][-5:]