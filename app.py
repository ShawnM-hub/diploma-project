import gradio as gr
import numpy as np
import pandas as pd
from src.inference import SentimentAnalyzer
from src.config import Config
from src.visualize import generate_wordcloud, generate_trend_line, generate_pie_chart, get_high_risk_comments
from bilibili_comments import extract_bvid, get_aid, fetch_comments, save_to_csv
import torch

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
    抓取视频评论并生成所有的可视化图表
    限制抓取100条进行快速演示（可调整参数）
    """
    if not url:
        return "<h3 style='color:red'>请输入有效的B站视频链接</h3>", "", "", pd.DataFrame()
        
    bvid = extract_bvid(url)
    if not bvid:
        return "<h3 style='color:red'>无法提取BVID，请检查链接格式</h3>", "", "", pd.DataFrame()
        
    aid = get_aid(bvid)
    if not aid:
        return "<h3 style='color:red'>提取AID失败，视频可能不存在</h3>", "", "", pd.DataFrame()
        
    # 爬取评论
    comments = fetch_comments(aid, max_count=max_comments)
    if not comments:
        return "<h3 style='color:yellow'>该视频没有读取到评论，可能受限或无评论</h3>", "", "", pd.DataFrame()
    
    # 自动保存一份到本地 CSV
    save_to_csv(comments, "comments.csv")
    
    texts = [c['Message'] for c in comments]
    times = [c['Time'] for c in comments]
    
    # 批量推理
    sentiments = []
    probs_list = []
    for text in texts:
        res = analyzer.predict(text)
        sentiments.append(res['class'])
        probs_list.append(res['probs'])
        
    # 生成可视化
    html_wordcloud = generate_wordcloud(texts, sentiments, Config.ID2LABEL)
    html_trend = generate_trend_line(times, sentiments, Config.ID2LABEL)
    html_pie = generate_pie_chart(sentiments, Config.ID2LABEL)
    
    # 提取高危评论
    df_risk = get_high_risk_comments(comments, sentiments, probs_list, Config.ID2LABEL)
    
    return html_wordcloud, html_trend, html_pie, df_risk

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

with gr.Blocks(title="情感分析系统", theme=theme, css=css) as demo:
    with gr.Column(elem_classes="container"):
        gr.Markdown(
            """
            # 🎭 中文细粒度情感分析与舆情监测系统
            ### 基于 **Roberta-wwm** | 支持 **6种** 核心情感分类 | 专注评论数据分析与高危预警
            """,
            elem_classes="header-text"
        )
        
        with gr.Tabs():
            with gr.TabItem("📋 单条文本分析"):
                with gr.Row(variant="panel", equal_height=True):
                    with gr.Column(scale=1):
                        input_text = gr.Textbox(
                            label="📝 输入文本 (Input Text)",
                            placeholder="在这里输入一段中文评论，例如：这家店的味道真是太棒了！",
                            lines=5
                        )
                        
                        with gr.Row():
                            clear_btn = gr.Button("🗑️ 清空", variant="secondary")
                            submit_btn = gr.Button("🚀 开始分析 (Analyze)", variant="primary", scale=2)

                        gr.Markdown("### 💡 点击下方示例快速试用：")
                        gr.Examples(
                            examples=[
                                ["食堂饭菜里竟然吃出一只苍蝇，太恶心了，瞬间没胃口。", "Disgust (厌恶)"],
                                ["虽然这次考砸了，但只要努力复习，下次一定能过！加油！", "Happiness (喜悦)"],
                                ["天哪！竟然中了年会一等奖！简直不敢相信我的运气！", "Surprise (惊讶)"],
                                ["家里出了这么大的事，我真的不知道该怎么办了，好绝望...", "Sadness (悲伤)"],
                                ["楼上装修大周末的也不停，吵得人头都要炸了！有没有公德心啊！", "Anger (愤怒)"],
                                ["不想活了，感觉这个世界没有任何留恋的。", "Sadness (悲伤)"] # High Risk Example
                            ],
                            inputs=input_text,
                            label=None
                        )
                        
                    with gr.Column(scale=1):
                        output_label = gr.Label(label="🎯 分析结果 (Sentiment)", num_top_classes=1)
                        output_conf = gr.Label(label="📊 详细置信度 (Confidence Score)", num_top_classes=7)
                        
                        with gr.Accordion("🔍 高级：查看语义特征向量 (Semantic Features)", open=False):
                            output_feats = gr.Textbox(
                                label="[CLS] Token Vector (Top 20 dims)", 
                                max_lines=3
                            )

            with gr.TabItem("📺 B站视频舆情分析 (可视化)"):
                with gr.Row(variant="panel"):
                    with gr.Column(scale=3):
                        video_url = gr.Textbox(
                            label="🔗 输入B站视频链接",
                            placeholder="例如: https://www.bilibili.com/video/BV1Zfc9zvEEb/",
                            lines=1
                        )
                    with gr.Column(scale=1):
                        analyze_video_btn = gr.Button("📊 一键抓取并生成可视化报告", variant="primary", size="lg")
                        
                gr.Markdown("---")
                
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### ☁️ 情感词频词云 (6种情绪专色)")
                        cloud_html = gr.HTML(elem_classes="echart-box")
                    with gr.Column(scale=1):
                        gr.Markdown("### 🥏 评论情感整体占比")
                        pie_html = gr.HTML(elem_classes="echart-box")
                        
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 📈 情感随时间发布趋势分布")
                        trend_html = gr.HTML(elem_classes="echart-box")
                        
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 🚨 高危负面情绪评论预警 (按点赞排序)")
                        risk_table = gr.Dataframe(
                            headers=["用户名", "预测情感", "置信度", "评论内容", "点赞数", "时间"],
                            interactive=False,
                            wrap=True
                        )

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
    
    def clear_all():
        return None, None, None, ""
        
    clear_btn.click(
        fn=clear_all,
        inputs=None,
        outputs=[input_text, output_label, output_conf, output_feats]
    )
    
    # Event handlers for Tab 2
    analyze_video_btn.click(
        fn=analyze_video,
        inputs=[video_url],
        outputs=[cloud_html, trend_html, pie_html, risk_table]
    )

if __name__ == "__main__":
    import os
    os.environ['NO_PROXY'] = 'localhost,127.0.0.1'
    demo.launch(server_name="127.0.0.1", server_port=7863)
