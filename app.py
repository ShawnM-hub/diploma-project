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
    
    if not url:
        return "<h3 style='color:red'>请输入有效的视频链接</h3>", "", "", pd.DataFrame(), gr.update(visible=False), error_btn
        
    bvid = extract_bvid(url)
    if not bvid:
        return "<h3 style='color:red'>无法识别 BVID，请检查链接内容</h3>", "", "", pd.DataFrame(), gr.update(visible=False), error_btn
        
    aid = get_aid(bvid)
    if not aid:
        return "<h3 style='color:red'>获取 AID 失败，无法进行评论抓取</h3>", "", "", pd.DataFrame(), gr.update(visible=False), error_btn
        
    # 获取评论
    comments = fetch_comments(aid, max_count=max_comments)
    if not comments:
        return "<h3 style='color:yellow'>抓取到的有效评论为空或被反爬拦截</h3>", "", "", pd.DataFrame(), gr.update(visible=False), error_btn
    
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
    
    return html_wordcloud, html_trend, html_pie, df_risk, gr.update(visible=True), success_btn

# --- 分析历史管理函数 ---

def load_history_list():
    """从数据库加载已分析视频列表"""
    videos = list_analyzed_videos()
    if not videos:
        return gr.update(choices=[], value=None), "暂无分析记录"
    
    options = [f"{v['aid']} (共{v['comment_count']}条, 最近:{v['latest_comment_time']})" for v in videos]
    return gr.update(choices=options, value=None), f"成功加载 {len(options)} 条历史记录"

def load_history(selected_option):
    """加载选中的历史数据并回显"""
    if not selected_option:
        return gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), "请先选择历史记录"
    
    aid = selected_option.split(' ')[0]
    comments = get_comments_by_aid(aid)
    
    if not comments:
        return gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), "该记录数据为空"
    
    texts = [c['message'] for c in comments]
    times = [c['comment_time'] for c in comments]
    sentiments = [Config.LABEL2ID.get(c['sentiment_label'], 0) for c in comments]
    # 构建伪 probs (为了复用 visualization 逻辑)
    probs_list = []
    for c in comments:
        p = [0.0] * Config.NUM_CLASSES
        idx = Config.LABEL2ID.get(c['sentiment_label'], 0)
        p[idx] = c['confidence']
        probs_list.append(p)

    # 构造原格式 comments 以便复用 get_high_risk_comments
    orig_comments = [{'Username': c['username'], 'Message': c['message'], 'Likes': c['likes'], 'Time': c['comment_time']} for c in comments]

    html_wordcloud = generate_wordcloud(texts, sentiments, Config.ID2LABEL)
    html_trend = generate_trend_line(times, sentiments, Config.ID2LABEL)
    html_pie = generate_pie_chart(sentiments, Config.ID2LABEL)
    df_risk = get_high_risk_comments(orig_comments, sentiments, probs_list, Config.ID2LABEL)
    
    return html_wordcloud, html_trend, html_pie, df_risk, gr.update(visible=True), f"已成功回显 AID: {aid} 的分析结果"

def delete_history(selected_option):
    """删除选中记录"""
    if not selected_option:
        return gr.update(), "未选中记录"
    aid = selected_option.split(' ')[0]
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
            ### 模型架构 **Roberta-wwm** | 支持 **6类** 精细情感分析 | 实时分析舆情风险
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
                        
                gr.Markdown("---")
                
                with gr.Column(visible=False) as result_area:
                    with gr.Row():
                        with gr.Column(scale=1):
                            gr.Markdown("### 🍡 情感关联词云 (6类颜色映射)")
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
        outputs=[cloud_html, trend_html, pie_html, risk_table, result_area, analyze_video_btn]
    )
    
    # Event handlers for Tab 2 (History Management)
    refresh_hist_btn.click(
        fn=load_history_list,
        outputs=[history_dropdown, history_status]
    )
    
    load_hist_btn.click(
        fn=load_history,
        inputs=[history_dropdown],
        outputs=[cloud_html, trend_html, pie_html, risk_table, result_area, history_status]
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
    demo.launch(server_name="127.0.0.1", server_port=7863, theme=theme, css=css)
