import gradio as gr
import numpy as np
import pandas as pd
from src.inference import SentimentAnalyzer
from src.config import Config
from src.visualize import generate_wordcloud, generate_trend_line, generate_pie_chart, get_high_risk_comments
from src.db import init_db, save_comments, list_analyzed_videos, get_comments_by_aid, delete_video_comments, clear_all_comments
from bilibili_comments import extract_bvid, get_aid, fetch_comments, save_to_csv
import torch

# Initialize Environment
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.environ['NO_PROXY'] = 'localhost,127.0.0.1'

# Initialize Database
print("Initializing SQLite Database...")
init_db()

# Initialize Analyzer
print("Initializing Analyzer for UI...")
analyzer = SentimentAnalyzer()

def analyze_text(text):
    if not text or not text.strip():
        return "请输入内容 (Please Input)", None, ""

    result = analyzer.predict(text)
    probs = result['probs']
    label_idx = result['class']
    
    labels = Config.ID2LABEL
    label_str = labels.get(label_idx, "Unknown")
    
    confidences = {
        label: float(probs[i]) for i, label in labels.items()
    }
    
    features_preview = result['features'][:20].tolist() 
    feature_str = str(features_preview) + "..."
    
    return label_str, confidences, feature_str

def analyze_video(url, max_comments=100):
    """
    抓取 B 站视频评论并进行情感分析
    默认获取前 100 条热门/最新评论进行分析
    """
    error_btn = gr.update(interactive=True, value="🚀 开始视频情感分析", variant="stop")
    success_btn = gr.update(interactive=True, value="✅ 视频情感分析完成", variant="primary")
    
    try:
        if not url:
            return "<h3 style='color:red'>请输入有效的视频链接</h3>", "", "", pd.DataFrame(), gr.update(visible=False), error_btn, None
            
        bvid = extract_bvid(url)
        if not bvid:
            return "<h3 style='color:red'>无法识别 BVID，请检查链接内容</h3>", "", "", pd.DataFrame(), gr.update(visible=False), error_btn, None
            
        aid, title = get_aid(bvid)
        if not aid:
            return "<h3 style='color:red'>获取 AID 失败，无法进行评论抓取</h3>", "", "", pd.DataFrame(), gr.update(visible=False), error_btn, None
            
        # 保存视频元数据（标题）
        from src.db import save_video_meta
        save_video_meta(aid, title)
            
        # 获取评论
        comments = fetch_comments(aid, max_count=max_comments)
        if not comments:
            return "<h3 style='color:yellow'>抓取到的有效评论为空或被反爬拦截</h3>", "", "", pd.DataFrame(), gr.update(visible=False), error_btn, None
        
        # 临时存储到 CSV
        save_to_csv(comments, "comments.csv")
        
        texts = [c['Message'] for c in comments]
        times = [c['Time'] for c in comments]
        
        # 全部预测
        sentiments = []
        probs_list = []
        for text in texts:
            res = analyzer.predict(text)
            sentiments.append(res['class'])
            probs_list.append(res['probs'])
            
        # 保存至 SQLite 进行持久化 (INSERT OR IGNORE 处理重复)
        print(f"Saving {len(comments)} comments to SQLite database...")
        save_comments(aid, comments, sentiments, probs_list, Config.ID2LABEL)
            
        # 生成可视化结果
        html_wordcloud = generate_wordcloud(texts, sentiments, Config.ID2LABEL)
        html_trend = generate_trend_line(times, sentiments, Config.ID2LABEL)
        html_pie = generate_pie_chart(sentiments, Config.ID2LABEL)
        
        # 高危言论表
        df_risk = get_high_risk_comments(comments, sentiments, probs_list, Config.ID2LABEL)
        
        # 返回结果的同时，将原始数据存入 State
        session_data = {
            "comments": comments,
            "sentiments": sentiments,
            "probs": probs_list
        }
        
        return html_wordcloud, html_trend, html_pie, df_risk, gr.update(visible=True), success_btn, session_data

    except Exception as e:
        print(f"Error in analyze_video: {str(e)}")
        import traceback
        traceback.print_exc()
        return f"<h3 style='color:red'>分析过程发生错误: {str(e)}</h3>", "", "", pd.DataFrame(), gr.update(visible=False), error_btn, None

# --- 分析历史管理函数 ---

def load_history_list():
    """从数据库加载已分析视频列表"""
    videos = list_analyzed_videos()
    if not videos:
        return gr.update(choices=[], value=None), "暂无分析记录"
    
    options = []
    for v in videos:
        display_name = v['title'] if v.get('title') else "未知标题"
        options.append(f"{display_name} ({v['aid']}) [共{v['comment_count']}条, 最近:{v['latest_comment_time']}]")
    
    return gr.update(choices=options, value=None), f"成功加载 {len(options)} 条历史记录"

def load_history(selected_option):
    """加载选中的历史数据并回显"""
    if not selected_option:
        return gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), "请先选择历史记录", None
    
    # 从格式为 "标题 (AID) [...]" 的字符串中通过正则提取 AID
    import re
    match = re.search(r'\(([^)]+)\)', selected_option)
    if not match:
        # 兜底：尝试原来的空格分隔方式
        aid = selected_option.split(' ')[0]
    else:
        aid = match.group(1)

    comments_db = get_comments_by_aid(aid)
    
    if not comments_db:
        return gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), "该记录数据为空", None
    
    # 转换为 analyze_video 兼容的格式
    comments = []
    sentiments = []
    probs_list = []
    
    for c in comments_db:
        comments.append({
            'Username': c['username'],
            'Message': c['message'],
            'Likes': c['likes'],
            'Time': c['comment_time']
        })
        s_idx = Config.LABEL2ID.get(c['sentiment_label'], 0)
        sentiments.append(s_idx)
        # 构建特征伪概率
        p = [0.0] * Config.NUM_CLASSES
        p[s_idx] = c['confidence']
        probs_list.append(p)

    texts = [c['Message'] for c in comments]
    times = [c['Time'] for c in comments]

    html_wordcloud = generate_wordcloud(texts, sentiments, Config.ID2LABEL)
    html_trend = generate_trend_line(times, sentiments, Config.ID2LABEL)
    html_pie = generate_pie_chart(sentiments, Config.ID2LABEL)
    df_risk = get_high_risk_comments(comments, sentiments, probs_list, Config.ID2LABEL)
    
    session_data = {
        "comments": comments,
        "sentiments": sentiments,
        "probs": probs_list
    }
    
    return html_wordcloud, html_trend, html_pie, df_risk, gr.update(visible=True), f"已成功回显 AID: {aid} 的分析结果", session_data

def apply_filters(session_data, keyword, sentiment_filters):
    """
    根据筛选条件对已分析数据进行过滤
    """
    if not session_data:
        return gr.update(), gr.update(), gr.update(), gr.update(), "请先进行视频分析"

    comments = session_data["comments"]
    sentiments = session_data["sentiments"]
    probs = session_data["probs"]

    # 1. 过滤：关键词和情感分类
    filtered_comments = []
    filtered_sentiments = []
    filtered_probs = []
    
    allowed_ids = [Config.LABEL2ID[s] for s in sentiment_filters] if sentiment_filters else list(Config.ID2LABEL.keys())

    for c, s, p in zip(comments, sentiments, probs):
        if keyword and keyword.strip().lower() not in c['Message'].lower():
            continue
        if s not in allowed_ids:
            continue
        
        filtered_comments.append(c)
        filtered_sentiments.append(s)
        filtered_probs.append(p)

    if not filtered_comments:
        return "", "", "", pd.DataFrame(), f"筛选后结果为空"

    # 重新生成可视化展示块 (全量符合条件的数据)
    texts = [c['Message'] for c in filtered_comments]
    times = [c['Time'] for c in filtered_comments]

    html_wordcloud = generate_wordcloud(texts, filtered_sentiments, Config.ID2LABEL)
    html_trend = generate_trend_line(times, filtered_sentiments, Config.ID2LABEL)
    html_pie = generate_pie_chart(filtered_sentiments, Config.ID2LABEL)
    df_risk = get_high_risk_comments(filtered_comments, filtered_sentiments, filtered_probs, Config.ID2LABEL)

    return html_wordcloud, html_trend, html_pie, df_risk, f"筛选完成：共 {len(filtered_comments)} 条符合条件的数据"

def delete_history(selected_option):
    """删除选中记录"""
    if not selected_option:
        return gr.update(), "未选中记录"
    
    import re
    match = re.search(r'\(([^)]+)\)', selected_option)
    if not match:
        aid = selected_option.split(' ')[0]
    else:
        aid = match.group(1)

    delete_video_comments(aid)
    # 重新加载列表
    new_choices_update, msg = load_history_list()
    return new_choices_update, f"已删除 AID: {aid} 的所有分析数据"

def clear_all_history():
    """清空所有记录"""
    clear_all_comments()
    return gr.update(choices=[], value=None), "已清空全部分析历史"

# Setup Gradio Interface with Custom Theme
theme = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="slate",
    font=[gr.themes.GoogleFont("Noto Sans SC"), "ui-sans-serif", "system-ui", "sans-serif"]
)

css = """
.container {max-width: 1200px; margin: auto; padding-top: 20px}
.header-text {text-align: center; margin-bottom: 20px}
.footer-text {text-align: center; margin-top: 40px; color: #888; font-size: 0.8em}
.echart-box {width: 100%; height: 500px; border: 1px solid #eee; border-radius: 8px; margin-bottom: 10px; overflow: hidden}
"""

with gr.Blocks(title="情感分析系统") as demo:
    with gr.Column(elem_classes="container"):
        gr.Markdown(
            """
            # 🚀 跨模态文本情感分析与舆情监测系统
            ### 模型架构 **Roberta-wwm** | 支持 **7类** 精细情感分析 | 实时分析舆情风险
            """,
            elem_classes="header-text"
        )
        
        with gr.Tabs():
            with gr.TabItem("💡 单文本深度分析"):
                with gr.Row(variant="panel", equal_height=True):
                    with gr.Column(scale=1):
                        input_text = gr.Textbox(
                            label="⚖️ 待分析文本 (Input Text)",
                            placeholder="请输入一段需要分析的文本，例如：“这电影太烂了，真是浪费时间！”",
                            lines=5
                        )
                        
                        with gr.Row():
                            clear_btn = gr.Button("🗑️ 清 空", variant="secondary")
                            submit_btn = gr.Button("🔍 开始分析 (Analyze)", variant="primary", scale=2)

                        gr.Markdown("### 📊 测试用例·典型实例展示")
                        gr.Examples(
                            examples=[
                                ["考上心仪的大学了，今天真是太开心了！", "Happiness (喜悦)"],
                                ["努力了这么久还是失败了，心里空落落的...", "Sadness (悲伤)"],
                                ["你到底在干什么？不要再来挑战我的底线！", "Anger (愤怒)"],
                                ["这饭菜难吃极了，厨师根本不会做菜吧", "Disgust (厌恶)"],
                                ["天哪，这种事情怎么可能发生？太离谱了", "Surprise (惊讶)"],
                                ["我感觉身后总有人在跟着我，心里很发毛", "Fear (恐惧)"]
                            ],
                            inputs=input_text,
                            label=None
                        )
                        
                    with gr.Column(scale=1):
                        output_label = gr.Label(label="🚩 预测分类 (Sentiment)", num_top_classes=1)
                        output_conf = gr.Label(label="📈 置信分布 (Confidence Score)", num_top_classes=7)
                        
                        with gr.Accordion("🧩 词向量语义特征预览 (Semantic Features)", open=False):
                            output_feats = gr.Textbox(
                                label="[CLS] Token Vector (Top 20 dims)", 
                                max_lines=3
                            )

            with gr.TabItem("📺 B站视频分析 (舆情监测)"):
                # 定义 Session 状态存储当前的分析数据 (内存缓存)
                session_data = gr.State(None)

                with gr.Row(variant="panel"):
                    with gr.Column(scale=2):
                        video_url = gr.Textbox(
                            label="📥 粘贴 B 站视频链接",
                            placeholder="例如: https://www.bilibili.com/video/BV*********/",
                            lines=1
                        )
                    with gr.Column(scale=1):
                        max_comm_slider = gr.Slider(
                            minimum=20, 
                            maximum=1000, 
                            step=20, 
                            value=100, 
                            label="🔢 抓取评论数量 (Max Comments)"
                        )
                    with gr.Column(scale=1):
                        analyze_video_btn = gr.Button("🚀 开启视频情感分析", variant="primary", size="lg")
                
                # --- 新增分析结果筛选面板 ---
                with gr.Row(variant="panel", elem_id="filter_panel"):
                    with gr.Column(scale=2):
                        filter_keyword = gr.Textbox(
                            label="🔍 关键词搜索 (Search in Comments)",
                            placeholder="输入关键词实时过滤内容...",
                            lines=1
                        )
                    with gr.Column(scale=3):
                        filter_sentiment = gr.CheckboxGroup(
                            choices=list(Config.ID2LABEL.values()),
                            value=list(Config.ID2LABEL.values()),
                            label="🎭 情感类别过滤 (Sentiment Filter)",
                            interactive=True,
                        )
                    with gr.Column(scale=1):
                        filter_status = gr.Markdown("💡 *建议结合分布图进行时间轴缩放*")
                        reset_filter_btn = gr.Button("🔄 重置所有筛选", variant="secondary")

                gr.Markdown("---")
                
                with gr.Column(visible=False) as result_area:
                    with gr.Row():
                        with gr.Column(scale=1):
                            gr.Markdown("### 🍡 情感关联词云 (TF-IDF 权重)")
                            cloud_html = gr.HTML(elem_classes="echart-box")
                        with gr.Column(scale=1):
                            gr.Markdown("### 🍰 评论情感比例分布")
                            pie_html = gr.HTML(elem_classes="echart-box")
                            
                    with gr.Row():
                        with gr.Column(scale=1):
                            gr.Markdown("### 📈 情感时间趋势分布")
                            trend_html = gr.HTML(elem_classes="echart-box")
                            
                    with gr.Row():
                        with gr.Column(scale=1):
                            gr.Markdown("### ⚠️ 高危言论预警列表 (按点赞排序)")
                            risk_table = gr.Dataframe(
                                headers=["用户名", "预测情感", "置信度", "评论内容", "点赞数", "时间"],
                                interactive=False,
                                wrap=True
                            )
                
                # --- 分析历史区域 ---
                with gr.Accordion("📂 分析历史 (History Records)", open=True):
                    with gr.Row():
                        # 使用一个辅助函数在初始化时拉取一次列表
                        def _init_history_choices():
                            updates, _ = load_history_list()
                            return updates["choices"], updates["value"]

                        init_choices, init_value = _init_history_choices()
                        
                        history_dropdown = gr.Dropdown(
                            label="已分析视频记录", 
                            choices=init_choices, 
                            value=init_value,
                            scale=3
                        )
                        refresh_hist_btn = gr.Button("🔄 刷新列表", scale=1)
                    
                    with gr.Row():
                        load_hist_btn = gr.Button("📑 查看该记录", variant="primary")
                        delete_hist_btn = gr.Button("🗑️ 删除该记录", variant="stop")
                        clear_all_btn = gr.Button("🧨 清空所有记录", variant="stop")
                    
                    # 动态初始化状态文本
                    _, init_msg = load_history_list()
                    history_status = gr.Markdown(init_msg)

        gr.Markdown(
            "© 2026 Chinese Sentiment Analysis Project | Powered by PyTorch, Gradio & Pyecharts",
            elem_classes="footer-text"
        )

    # Event handlers for Tab 1
    submit_btn.click(
        fn=analyze_text,
        inputs=input_text,
        outputs=[output_label, output_conf, output_feats]
    )
    
    def clear_all_inputs():
        return None, None, None, ""
        
    clear_btn.click(
        fn=clear_all_inputs,
        inputs=None,
        outputs=[input_text, output_label, output_conf, output_feats]
    )
    
    # Event handlers for Tab 2 (New Analysis)
    analyze_video_btn.click(
        fn=lambda: (gr.update(interactive=False, value="⏳ 正在抓取并分析中，预计耗时..."), gr.update(visible=False)),
        inputs=None,
        outputs=[analyze_video_btn, result_area]
    ).then(
        fn=analyze_video,
        inputs=[video_url, max_comm_slider],
        outputs=[cloud_html, trend_html, pie_html, risk_table, result_area, analyze_video_btn, session_data]
    )

    # --- 筛选联动事件 ---
    filter_inputs = [session_data, filter_keyword, filter_sentiment]
    filter_outputs = [cloud_html, trend_html, pie_html, risk_table, filter_status]
    
    filter_keyword.change(fn=apply_filters, inputs=filter_inputs, outputs=filter_outputs)
    filter_sentiment.change(fn=apply_filters, inputs=filter_inputs, outputs=filter_outputs)

    def reset_filters():
        return "", list(Config.ID2LABEL.values())
    
    reset_filter_btn.click(
        fn=reset_filters, 
        outputs=[filter_keyword, filter_sentiment]
    ).then(
        fn=apply_filters, inputs=filter_inputs, outputs=filter_outputs
    )
    
    # Event handlers for Tab 2 (History Management)
    refresh_hist_btn.click(
        fn=load_history_list,
        outputs=[history_dropdown, history_status]
    )
    
    load_hist_btn.click(
        fn=load_history,
        inputs=[history_dropdown],
        outputs=[cloud_html, trend_html, pie_html, risk_table, result_area, history_status, session_data]
    ).then(
        fn=reset_filters,
        outputs=[filter_keyword, filter_sentiment]
    )
    
    delete_hist_btn.click(
        fn=delete_history,
        inputs=[history_dropdown],
        outputs=[history_dropdown, history_status]
    )
    
    clear_all_btn.click(
        fn=clear_all_history,
        outputs=[history_dropdown, history_status]
    )

if __name__ == "__main__":
    # 尝试使用指定端口启动，如果冲突则自动寻找可用端口
    try:
        demo.launch(server_name="127.0.0.1", server_port=7863, theme=theme, css=css)
    except OSError:
        print("Port 7863 is occupied, trying to find an available port...")
        demo.launch(server_name="127.0.0.1", theme=theme, css=css)
