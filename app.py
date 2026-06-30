import os
import datetime
import re
import json
import requests
import pandas as pd
from io import BytesIO
from flask import Flask, render_template, request, send_file
from docx import Document
from docx.shared import Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
import html2docx  
from llm_classifier import classify_department, classify_department_batch
from rag_engine import RAGEngine
from qa_service import answer_question, reload_rag  

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "outputs"
CONFIG_DIR = os.path.dirname(os.path.abspath(__file__))

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ---------- 配置文件路径 ----------
CONTACTS_CONFIG_FILE = os.path.join(CONFIG_DIR, "contacts_data.json")
EXCLUDED_DEPARTMENTS_CONFIG_FILE = os.path.join(CONFIG_DIR, "excluded_departments.json")

# 加载排除部门配置（如果存在）
def load_excluded_departments():
    try:
        with open(EXCLUDED_DEPARTMENTS_CONFIG_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return set(data.get("departments", []))
    except:
        return set()

# ---------- 回访重派核心函数（从原系统移植）----------
def clean_order_id(val):
    if pd.isna(val):
        return ""
    s = str(val).strip()
    if s.endswith(".0"):
        return s[:-2]
    return s

dispatch_rag = None

def get_dispatch_rag():
    """懒加载派单 RAG，避免 Flask 启动时就读取 Excel 和加载模型。"""
    global dispatch_rag
    if dispatch_rag is None:
        dispatch_rag = RAGEngine("2025年.xlsx")
    return dispatch_rag

def auto_assign_departments(input_excel, output_excel):
    df = pd.read_excel(input_excel, engine="openpyxl")

    if "诉求内容" not in df.columns:
        raise Exception("Excel缺少【诉求内容】列")

    questions = df["诉求内容"].fillna("").astype(str).tolist()
    rag = get_dispatch_rag()

    # 优先走批量检索，避免每条诉求单独 encode。
    if hasattr(rag, "batch_search"):
        cases_list = rag.batch_search(questions, top_k=5)
    else:
        cases_list = [rag.search(text, top_k=5) for text in questions]

    # 分类器内部会先按高相似度/部门投票直返，只有不确定时才调用 LLM。
    depts = classify_department_batch(questions, cases_list)

    df["处理部门"] = depts
    df.to_excel(output_excel, index=False)
    return output_excel

def clean_department_name(dept_string):
    if not isinstance(dept_string, str) or not dept_string.strip():
        return "未知部门"
    dept_list = re.split(r"\s*[，,]\s*", dept_string.strip())
    valid_depts = [d.strip() for d in dept_list if d.strip()]
    if not valid_depts:
        return "未分类"
    if valid_depts[0] == "玉泉分中心" and len(valid_depts) > 1:
        return valid_depts[1]
    return valid_depts[0]

def exclude_departments(df, excluded_set):
    if df.empty or not excluded_set:
        return df
    return df[~df["最终处理部门"].isin(excluded_set)].copy()

def generate_html_report(df_summary, start_dt, end_dt):
    total_new = df_summary["新增工单数量"].sum() if not df_summary.empty else 0
    total_duplicate = df_summary["重复工单数量"].sum() if not df_summary.empty else 0

    rows = [f"""<!DOCTYPE html>
<html>
<head><meta charset="UTF-8"><style>
    body {{ font-family: "宋体", SimSun; margin: 20px; }}
    h1 {{ text-align: center; font-size: 22pt; }}
    .summary {{ font-size: 15pt; text-indent: 2em; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 10px; }}
    th, td {{ border: 1px solid #000; padding: 8px; text-align: center; }}
    th {{ background-color: #f0f0f0; }}
</style></head>
<body>
<h1>回访重派工单专报</h1>
<p class="summary">{start_dt.strftime('%Y年%m月%d日%H时')}-{end_dt.strftime('%Y年%m月%d日%H时')}，玉泉区反复回访重派工单{total_duplicate}件，首次回访重派工单{total_new}件，主要涉及以下部门：</p>
<table>
<tr><th>序号</th><th>处办部门</th><th>首次回访重派工单</th><th>反复回访重派工单</th><th>总计</th></tr>
"""]
    if not df_summary.empty:
        rows.extend(
            f"<tr><td>{row['排名']}</td><td>{row['处理部门']}</td><td>{row['新增工单数量']}</td><td>{row['重复工单数量']}</td><td>{row['总工单数量']}</td></tr>"
            for _, row in df_summary.iterrows()
        )
    else:
        rows.append("<tr><td colspan='5'>暂无数据</td></tr>")
    rows.append("</table></body></html>")
    return "".join(rows)

def process_reassign_orders(total_path, daily_path, output_dir, start_dt, end_dt, excluded_set):
    """核心处理逻辑，返回生成的文件路径列表"""
    df_total = pd.read_excel(total_path)
    df_daily = pd.read_excel(daily_path)

    # 清洗工单号
    df_total["服务单号"] = df_total["服务单号"].apply(clean_order_id)
    df_daily["服务单号"] = df_daily["服务单号"].apply(clean_order_id)
    df_total = df_total[df_total["服务单号"] != ""]
    df_daily = df_daily[df_daily["服务单号"] != ""]

    total_ids = set(df_total["服务单号"])
    df_new = df_daily[~df_daily["服务单号"].isin(total_ids)].copy()
    df_dup = df_daily[df_daily["服务单号"].isin(total_ids)].copy()

    df_new["最终处理部门"] = df_new["处理部门"].apply(clean_department_name)
    df_dup["最终处理部门"] = df_dup["处理部门"].apply(clean_department_name)
    df_new["工单类型"] = "新增工单"
    df_dup["工单类型"] = "重复工单"

    df_all = pd.concat([df_new, df_dup], ignore_index=True)
    df_processed = exclude_departments(df_all, excluded_set)

    # 统计汇总
    if not df_processed.empty:
        new_stats = df_processed[df_processed["工单类型"]=="新增工单"].groupby("最终处理部门").size()
        dup_stats = df_processed[df_processed["工单类型"]=="重复工单"].groupby("最终处理部门").size()
        total_stats = df_processed.groupby("最终处理部门").size()
        summary_data = []
        for dept in total_stats.index:
            summary_data.append({
                "处理部门": dept,
                "新增工单数量": int(new_stats.get(dept, 0)),
                "重复工单数量": int(dup_stats.get(dept, 0)),
                "总工单数量": int(total_stats.get(dept, 0))
            })
        df_summary = pd.DataFrame(summary_data)
        df_summary = df_summary.sort_values("总工单数量", ascending=False).reset_index(drop=True)
        df_summary.insert(0, "排名", range(1, len(df_summary)+1))
    else:
        df_summary = pd.DataFrame(columns=["排名","处理部门","新增工单数量","重复工单数量","总工单数量"])

    # 更新总工单并保存
    df_total_updated = pd.concat([df_total, df_new], ignore_index=True)
    total_filename = f"总工单_更新_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    total_path_out = os.path.join(output_dir, total_filename)
    df_total_updated.to_excel(total_path_out, index=False)

    # 生成统计报告 Excel
    report_filename = f"回访重派统计_{start_dt.strftime('%m%d%H')}-{end_dt.strftime('%m%d%H')}.xlsx"
    report_path_out = os.path.join(output_dir, report_filename)
    with pd.ExcelWriter(report_path_out, engine="openpyxl") as writer:
        df_summary.to_excel(writer, sheet_name="统计汇总", index=False)
        if not df_processed.empty:
            detail_cols = ["最终处理部门","工单类型","处理部门","服务单号"] + [c for c in df_processed.columns if c not in ["最终处理部门","工单类型","处理部门","服务单号"]]
            df_processed[detail_cols].to_excel(writer, sheet_name="全部明细", index=False)
            for dept in df_summary["处理部门"]:
                dept_data = df_processed[df_processed["最终处理部门"] == dept]
                if not dept_data.empty:
                    safe_name = str(dept).replace("/","_")[:25]
                    dept_data[detail_cols].to_excel(writer, sheet_name=f"明细_{safe_name}", index=False)

    # 生成 Word 日报
    html_content = generate_html_report(df_summary, start_dt, end_dt)
    word_filename = report_filename.replace(".xlsx", ".docx")
    word_path_out = os.path.join(output_dir, word_filename)
    doc_bytes = html2docx.html2docx(html_content, title="回访重派工单专报")
    with open(word_path_out, "wb") as f:
        f.write(doc_bytes.getvalue())

    return total_path_out, report_path_out, word_path_out

# ---------- 原有四率日报功能 ----------
def calculate_stats(group_df, name_field):
    result = []
    grouped = group_df.groupby(name_field)
    for name, group in grouped:
        total = len(group)
        if total == 0:
            continue
        response_rate = group["答复时间"].notna().sum() / total * 100
        finish_rate = (group["状态"] == "办结").sum() / total * 100
        solve_rate = (group["解决程度"] == "解决").sum() / total * 100
        evaluated = group[group["满意程度"].notna()]
        if len(evaluated) > 0:
            satisfy_rate = (evaluated["满意程度"].isin(["满意","基本满意","非常满意"]).sum() / len(evaluated) * 100)
        else:
            satisfy_rate = 0
        score = response_rate*0.2 + solve_rate*0.3 + satisfy_rate*0.3 + finish_rate*0.2
        result.append([name, round(score,2), round(response_rate,2), round(solve_rate,2), round(satisfy_rate,2), round(finish_rate,2)])
    stat_df = pd.DataFrame(result, columns=[name_field,"四率得分","响应率","解决率","满意率","办结率"])
    return stat_df.sort_values("四率得分", ascending=False)

def generate_daily_report(filepath):
    import re
    df = pd.read_excel(filepath)
    df.columns = df.columns.str.strip()

    today = datetime.date.today()
    today_str = today.strftime("%Y年%m月%d日")
    issue_no = f"第{today.timetuple().tm_yday + 1000}期"

    # ---------- 基础统计 ----------
    total_orders = len(df)
    finished = (df["状态"] == "办结").sum()
    processing = (df["状态"] == "部门处办中").sum()
    pending_review = (df["状态"] == "待回访").sum()

    if "智能回访结果" in df.columns:
        failed = (df["智能回访结果"] == "失败").sum()
        no_answer = (df["智能回访结果"] == "未接通").sum()
    else:
        failed = 0
        no_answer = 0

    # ---------- 预处理：重派扣分（一次性计算每行）----------
    sat_list = ["满意", "基本满意", "非常满意"]
    # 判定是否为不合格工单
    mask = (df["解决程度"] != "解决") | (~df["满意程度"].isin(sat_list))
    if "是否行政调解" in df.columns:
        mask &= (df["是否行政调解"] != "是")
    if "行政调解类型" in df.columns:
        mask &= df["行政调解类型"].isna()
    df["不合格"] = mask

    def count_reassign(title):
        if pd.isna(title):
            return 0
        return len(re.findall(r"【回访重派】", str(title)))
    df["重派次数"] = df["标题/目的"].apply(count_reassign)
    df["重派扣分_每单"] = df["重派次数"] * 0.01
    df.loc[~df["不合格"], "重派扣分_每单"] = 0

    # 准备部门字段
    df["镇街"] = df["发生区域"].astype(str).str.split("-").str[-1]
    df = df[~df["镇街"].isin(["玉泉区", "呼和浩特市"])]
    df["最终处理部门"] = df["处理部门"].apply(clean_department_name)

    # 委办局字段
    df["委办局"] = df["处理部门"].astype(str).str.split(",").str[0].str.strip()

    # ---------- 部门四率统计函数（使用 groupby 聚合）----------
    def calc_dept_stats_fast(group_col, source_df):
        # 计算四率指标
        grouped = source_df.groupby(group_col).agg(
            有效回访=(group_col, "size"),
            答复率=("答复时间", lambda x: x.notna().sum()),
            办结数=("状态", lambda x: (x == "办结").sum()),
            解决数=("解决程度", lambda x: (x == "解决").sum()),
            满意数=("满意程度", lambda x: x.isin(sat_list).sum() if x.notna().any() else 0),
            评价数=("满意程度", "count"),
            重派扣分=("重派扣分_每单", "sum")
        ).reset_index()
        grouped["响应率"] = grouped["答复率"] / grouped["有效回访"] * 100
        grouped["办结率"] = grouped["办结数"] / grouped["有效回访"] * 100
        grouped["解决率"] = grouped["解决数"] / grouped["有效回访"] * 100
        grouped["满意率"] = 0.0
        valid_eval = grouped["评价数"] > 0
        grouped.loc[valid_eval, "满意率"] = grouped.loc[valid_eval, "满意数"] / grouped.loc[valid_eval, "评价数"] * 100
        grouped["四率得分"] = (
            grouped["响应率"] * 0.2 + grouped["解决率"] * 0.3 +
            grouped["满意率"] * 0.3 + grouped["办结率"] * 0.2
        )
        grouped["推诿扣分"] = 0.0
        grouped["超期扣分"] = 0.0
        grouped["综合得分"] = grouped["四率得分"] - grouped["重派扣分"] - grouped["推诿扣分"] - grouped["超期扣分"]

        # 保留并重命名列
        result = grouped[[
            group_col, "有效回访", "四率得分", "响应率", "解决率", "满意率", "办结率",
            "重派扣分", "推诿扣分", "超期扣分", "综合得分"
        ]].round(2)
        return result.sort_values("综合得分", ascending=False)

    town_df = calc_dept_stats_fast("镇街", df)

    # 委办局过滤
    exclude_keywords = ["街道", "镇", "办事处"]
    bureau_source = df[~df["委办局"].str.contains("|".join(exclude_keywords), na=False)]
    bureau_df = calc_dept_stats_fast("委办局", bureau_source)

    bureau_1_list = ["市场监督管理局","城市管理综合执法局","教育局","住建局","消防救援大队"]
    bureau_2_list = [
        "农牧局","退役军人事务局","工信和科技局","烟草专卖局","公安局",
        "行政审批政务服务和数据管理局","环境卫生服务中心","人力资源和社会保障局",
        "发展投资有限公司","文体旅游广电局","商务局","卫生健康委员会",
        "内蒙古天睿文化发展有限公司","医疗保障局","园林建设服务中心",
        "景区服务中心","土地整理项目服务中心"
    ]
    bureau_1_df = bureau_df[bureau_df["委办局"].isin(bureau_1_list)].copy()
    bureau_2_df = bureau_df[bureau_df["委办局"].isin(bureau_2_list)].copy()

    # ---------- 回访重派统计 ----------
    start_dt = datetime.datetime.combine(today, datetime.time.min)
    end_dt = datetime.datetime.combine(today, datetime.time.max)
    excluded_set = load_excluded_departments()
    _, report_path, _ = process_reassign_orders(
        "total.xlsx", filepath, OUTPUT_FOLDER, start_dt, end_dt, excluded_set
    )
    df_summary = pd.read_excel(report_path, sheet_name="统计汇总")
    reassign_count = df_summary["总工单数量"].sum() if not df_summary.empty else 0

    # ---------- 构建 Word 文档 ----------
    doc = Document()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture("zp.jpeg", width=Inches(6))
    doc.add_heading(today_str, level=1)
    doc.add_paragraph(issue_no)

    # 一、当日工单统计
    doc.add_heading("一、当日工单统计", level=2)
    doc.add_paragraph(
        f"{today_str}0时--24时，我区共收到12345服务热线“接诉即办”工单{total_orders}件，退回0件，本级受理{total_orders}件。"
        f"其中办结{finished}件，部门处办中{processing}件，待回访{pending_review}件，回访重派{reassign_count}件，"
        f"智能回访失败{failed}件，智能回访未接通{no_answer}件。"
    )

    # 二、四率得分总表
    doc.add_heading(f"二、{today_str}0时--24时四率得分", level=2)
    total_resp = df["答复时间"].notna().sum() / total_orders * 100
    total_solve = (df["解决程度"] == "解决").sum() / total_orders * 100
    evaluated_total = df[df["满意程度"].notna()]
    total_sat = (evaluated_total["满意程度"].isin(sat_list).sum() / len(evaluated_total) * 100) if len(evaluated_total) > 0 else 0
    total_finish = finished / total_orders * 100
    total_score = total_resp*0.2 + total_solve*0.3 + total_sat*0.3 + total_finish*0.2
    total_penalty_all = df["重派扣分_每单"].sum()
    table = doc.add_table(rows=2, cols=8)
    headers = ["四率得分", "", "", "", "月度考核评分", "扣分", "", ""]
    sub_headers = ["响应率", "解决率", "满意率", "办结率", "", "推诿", "超期", "重派"]
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h
    for i, sh in enumerate(sub_headers):
        table.rows[1].cells[i].text = sh
    data_row = table.add_row().cells
    data_row[0].text = f"{total_resp:.2f}%"
    data_row[1].text = f"{total_solve:.2f}%"
    data_row[2].text = f"{total_sat:.2f}%"
    data_row[3].text = f"{total_finish:.2f}%"
    data_row[4].text = f"{total_score:.2f}"
    data_row[5].text = "0"
    data_row[6].text = "0"
    data_row[7].text = f"{total_penalty_all:.2f}"

    # 辅助函数：添加部门表格
    def add_dept_table(document, df_stat, title, col_name):
        document.add_heading(title, level=3)
        table = document.add_table(rows=1, cols=11)
        headers = ["序号", col_name, "有效回访", "响应率", "解决率", "满意率", "办结率", "重派扣分", "推诿扣分", "超期扣分", "综合得分"]
        for i, h in enumerate(headers):
            table.rows[0].cells[i].text = h
        df_sorted = df_stat.sort_values("综合得分", ascending=False).reset_index(drop=True)
        for idx, row in df_sorted.iterrows():
            r = table.add_row().cells
            r[0].text = str(idx+1)
            r[1].text = str(row[col_name])
            r[2].text = str(row["有效回访"])
            r[3].text = f"{row['响应率']:.2f}%"
            r[4].text = f"{row['解决率']:.2f}%"
            r[5].text = f"{row['满意率']:.2f}%"
            r[6].text = f"{row['办结率']:.2f}%"
            r[7].text = f"{row['重派扣分']:.2f}"
            r[8].text = f"{row['推诿扣分']:.2f}"
            r[9].text = f"{row['超期扣分']:.2f}"
            r[10].text = f"{row['综合得分']:.2f}"

    # 1. 镇街
    add_dept_table(doc, town_df, "1. 街道、镇办", "镇街")
    # 2. Ⅰ类委办局
    if not bureau_1_df.empty:
        add_dept_table(doc, bureau_1_df, "2. Ⅰ类委办局", "委办局")
    # 3. Ⅱ类委办局
    if not bureau_2_df.empty:
        add_dept_table(doc, bureau_2_df, "3. Ⅱ类委办局", "委办局")

    # 三、当日回访重派统计
    doc.add_heading("三、当日回访重派统计", level=2)
    if not df_summary.empty:
        total_new = df_summary["新增工单数量"].sum()
        total_dup = df_summary["重复工单数量"].sum()
        doc.add_paragraph(
            f"{today_str}0时--24时，反复回访重派工单{total_dup}件，首次回访重派工单{total_new}件，主要涉及以下部门："
        )
        table = doc.add_table(rows=1, cols=5)
        headers = ["序号", "处办部门", "首次回访重派", "反复回访重派", "总计"]
        for i, h in enumerate(headers):
            table.rows[0].cells[i].text = h
        for _, row in df_summary.iterrows():
            r = table.add_row().cells
            r[0].text = str(row["排名"])
            r[1].text = str(row["处理部门"])
            r[2].text = str(row["新增工单数量"])
            r[3].text = str(row["重复工单数量"])
            r[4].text = str(row["总工单数量"])
    else:
        doc.add_paragraph("无回访重派工单。")

    # 四、回访重派扣分工单情况
    doc.add_heading("四、回访重派扣分工单情况", level=2)
    penalty_detail = df[df["重派扣分_每单"] > 0]
    if not penalty_detail.empty:
        stat = penalty_detail.groupby("最终处理部门").size().reset_index(name="工单数量")
        total = stat["工单数量"].sum()
        stat["占比"] = stat["工单数量"] / total * 100
        stat = stat.sort_values("工单数量", ascending=False)
        table = doc.add_table(rows=1, cols=4)
        headers = ["序号", "处理部门", "工单数量", "占比"]
        for i, h in enumerate(headers):
            table.rows[0].cells[i].text = h
        for i, row in stat.iterrows():
            r = table.add_row().cells
            r[0].text = str(i+1)
            r[1].text = str(row["最终处理部门"])
            r[2].text = str(row["工单数量"])
            r[3].text = f"{row['占比']:.2f}%"
    else:
        doc.add_paragraph("无扣分工单数据。")

    # 五、超期、推诿工单（预留）
    doc.add_heading("五、超期、推诿工单", level=2)
    table = doc.add_table(rows=1, cols=5)
    headers = ["序号", "服务单号", "工单标题", "处理部门", "扣分类型"]
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h
    doc.add_paragraph("（当前无超期推诿数据）")

    # 六、24年未办结工单化解情况（预留）
    doc.add_heading("六、24年未办结工单化解情况", level=2)
    resolve_file = "24年未办结工单.xlsx"
    if os.path.exists(resolve_file):
        doc.add_paragraph("已加载化解数据（需进一步实现格式化）")
    else:
        doc.add_paragraph("暂无化解数据。")

    # 七、群诉工单（预留）
    doc.add_heading("七、群诉工单", level=2)
    doc.add_paragraph("暂无群诉工单数据。")

    # 保存
    output_file = os.path.join(OUTPUT_FOLDER, f"{today.strftime('%Y-%m-%d')}日报.docx")
    doc.save(output_file)
    return output_file

# ---------- Flask 路由 ----------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/dispatch", methods=["POST"])

def dispatch():

    file = request.files["excel"]

    input_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(input_path)

    output_path = os.path.join(
        OUTPUT_FOLDER,
        "智能分派_" + file.filename
    )

    auto_assign_departments(input_path, output_path)

    return send_file(output_path, as_attachment=True)

@app.route("/qa", methods=["POST"])
def qa():

    data = request.json

    question = data.get("question")
    session_id = data.get("session_id", "default")

    result = answer_question(question, session_id)

    return result
@app.route("/reload_knowledge", methods=["POST"])
def reload_knowledge():
    result = reload_rag()
    return result

@app.route("/qa_page")
def qa_page():
    return render_template("qa.html")
@app.route("/generate", methods=["POST"])
def generate():
    file = request.files["excel"]
    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)
    output_path = generate_daily_report(filepath)
    return send_file(output_path, as_attachment=True)

@app.route("/reassign", methods=["POST"])
def reassign():
    """新功能：回访重派工单处理"""
    total_file = request.files["total_file"]
    daily_file = request.files["daily_file"]
    start_str = request.form["start_time"]   # 格式 "2025-03-01 15:00"
    end_str = request.form["end_time"]

    start_dt = datetime.datetime.strptime(start_str, "%Y-%m-%d %H:%M")
    end_dt = datetime.datetime.strptime(end_str, "%Y-%m-%d %H:%M")

    total_path = os.path.join(UPLOAD_FOLDER, total_file.filename)
    daily_path = os.path.join(UPLOAD_FOLDER, daily_file.filename)
    total_file.save(total_path)
    daily_file.save(daily_path)

    excluded_set = load_excluded_departments()
    output_dir = OUTPUT_FOLDER

    total_out, report_out, word_out = process_reassign_orders(
        total_path, daily_path, output_dir, start_dt, end_dt, excluded_set
    )

    # 返回打包的 zip 或依次返回，这里简单返回 Excel 报告（可根据需要调整）
    return send_file(report_out, as_attachment=True)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)