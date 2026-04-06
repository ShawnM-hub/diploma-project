import jieba
import pandas as pd
from collections import Counter, defaultdict
from pyecharts import options as opts
from pyecharts.charts import WordCloud, Line, Pie, Grid
from pyecharts.globals import ThemeType
import datetime
import os
import re
import jieba.analyse

def wrap_html(chart):
    """
    将 Pyecharts 渲染的 HTML 嵌入到适合 Gradio HTML 组件的包裹里
    """
    html_content = chart.render_embed()
    html_res = f"""
    <iframe style="width: 100%; height: 500px; border: none;" srcdoc='
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="utf-8">
            <script src="https://assets.pyecharts.org/assets/v5/echarts.min.js"></script>
            <script src="https://assets.pyecharts.org/assets/v5/echarts-wordcloud.min.js"></script>
        </head>
        <body>
            {html_content.replace("'", "&#39;")}
        </body>
        </html>
    '></iframe>
    """
    return html_res

def generate_wordcloud(texts, sentiments, labels_map):
    """
    生成分6种情感颜色的词云 HTML
    """
    color_map = {
        0: "#9B59B6",   # Fear 恐惧 — 紫色
        1: "#7F8C8D",   # Disgust 厌恶 — 灰色
        2: "#E74C3C",   # Happiness 喜悦 — 红色
        3: "#F1C40F",   # Surprise 惊讶 — 金黄
        4: "#3498DB",   # Sadness 悲伤 — 蓝色
        5: "#2ECC71",   # Anger 愤怒 — 绿色
        6: "#000000"    # Neutral 中性 — 黑色
    }
    
    # 尝试加载百度停用词表
    stopwords_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "baidu_stopwords.txt")
    WORDS_IGNORE = set()
    if os.path.exists(stopwords_path):
        with open(stopwords_path, "r", encoding="utf-8") as f:
            WORDS_IGNORE = set([word.strip() for word in f.readlines()])
            
    if not WORDS_IGNORE:
        WORDS_IGNORE = {'可以', '这个', '没有', '就是', '还是', '我们', '你们', '他们', '什么', '怎么', '觉得', '真的', '一个', '这么', '那么', '出来', '所以', '这', '那', '就', '都', '啊', '了', '吧', '呢'}
    
    WORDS_IGNORE.update(['视频', '大家', '现在', '不是', '其实', '这种', '时候', '知道', '看到', '这样', '然后', '自己', '感觉', '很多', '还是', '因为', '觉得', '不过', '但是', 'doge', 'Doge'])
    
    # 1. 预处理文本并统计词的情感分布
    word_sentiment_counts = defaultdict(lambda: defaultdict(int))
    
    full_text_content = ""
    
    for text, sentiment in zip(texts, sentiments):
        # 剔除网名和 at 引用
        text = re.sub(r'回复\s*@.*?:', '', text)
        text = re.sub(r'@\S+', '', text)
        # 剔除 B 站表情符，如 [doge]
        text = re.sub(r'\[.*?\]', '', text)
        full_text_content += text + " "
        
        # 仅保留中文和英文（剔除数字）
        clean_text = ''.join(re.findall(r'[\u4e00-\u9fa5a-zA-Z]+', text))
        words = jieba.lcut(clean_text)
        words = [w for w in words if len(w) > 1 and w not in WORDS_IGNORE]
        for w in words:
            word_sentiment_counts[w][sentiment] += 1
            
    # 2. 使用 TF-IDF 提取 Top 100 关键词
    if stopwords_path and os.path.exists(stopwords_path):
        jieba.analyse.set_stop_words(stopwords_path)
    
    keywords_with_weight = jieba.analyse.extract_tags(full_text_content, topK=100, withWeight=True)
    
    all_data = []
    word_cloud_data = []
    
    # 3. 为关键词分配情感颜色
    for word, weight in keywords_with_weight:
        if word in WORDS_IGNORE or len(word) < 2:
            continue
            
        if word in word_sentiment_counts:
            dominant_sentiment = max(word_sentiment_counts[word].items(), key=lambda x: x[1])[0]
        else:
            dominant_sentiment = 6 # Neutral
            
        color = color_map.get(dominant_sentiment, "black")
        
        word_cloud_data.append((word, round(weight * 1000, 2)))
        all_data.append({
            "name": word,
            "value": round(weight * 1000, 2),
            "textStyle": {"color": color}
        })
            
    c = WordCloud(init_opts=opts.InitOpts(theme=ThemeType.LIGHT, width="100%", height="450px"))
    
    # 使用基础参数调用 add
    c.add(
        series_name="分类关联词",
        data_pair=[(n, v) for n, v in word_cloud_data[:1]], 
        word_size_range=[14, 55],
        shape="circle"
    )
    
    import random
    random.shuffle(all_data)

    # 通过直接修改 options 注入带颜色的数据及布局参数，解决 API 兼容性问题
    if "series" in c.options and len(c.options["series"]) > 0:
        series0 = c.options["series"][0]
        series0["data"] = all_data
        series0["rotationRange"] = [0, 0]
        series0["gridSize"] = 8  # 增加间距防止重叠
        series0["drawOutOfBound"] = False
        series0["width"] = "100%"
        series0["height"] = "100%"

    c.set_global_opts(
        title_opts=opts.TitleOpts(title="关键词情感分布 (TF-IDF)", pos_left="center"),
        tooltip_opts=opts.TooltipOpts(is_show=True),
        legend_opts=opts.LegendOpts(
            is_show=True, 
            pos_bottom="2%", 
            pos_left="center", 
            orient="horizontal"
        )
    )
    
    # 手动注入图例
    for sentiment_id, color in sorted(color_map.items()):
        label_name = labels_map.get(sentiment_id, str(sentiment_id))
        if label_name not in c.options["legend"][0]["data"]:
            c.options["legend"][0]["data"].append(label_name)
        
        dummy_series = {
            "type": "pie",
            "name": label_name,
            "radius": 0,
            "center": ["50%", "50%"],
            "data": [{"name": "", "value": 0}],
            "itemStyle": {"color": color},
            "label": {"show": False},
            "labelLine": {"show": False},
        }
        c.options["series"].append(dummy_series)
        
    return wrap_html(c)


def generate_trend_line(times, sentiments, labels_map):
    """
    生成情感随时间变化的折线图 HTML
    """
    df = pd.DataFrame({'time': pd.to_datetime(times), 'sentiment': sentiments})
    df['hour'] = df['time'].dt.floor('h')
    
    pivot_df = df.groupby(['hour', 'sentiment']).size().unstack(fill_value=0)
    hours_str = [h.strftime('%m-%d %H:%M') for h in pivot_df.index]
    
    color_map = {
        0: "#9B59B6", 1: "#7F8C8D", 2: "#E74C3C", 
        3: "#F1C40F", 4: "#3498DB", 5: "#2ECC71", 6: "#000000"
    }
    
    line = Line(init_opts=opts.InitOpts(theme=ThemeType.LIGHT, width="100%", height="450px"))
    line.add_xaxis(hours_str)
    
    for col in pivot_df.columns:
        label_name = labels_map.get(col, f"Label {col}")
        label_name = label_name.split(' ')[0]
        color = color_map.get(col, "#000000")
        line.add_yaxis(
            label_name, 
            pivot_df[col].tolist(), 
            is_smooth=True, 
            label_opts=opts.LabelOpts(is_show=False),
            color=color
        )
        
    line.set_global_opts(
        title_opts=opts.TitleOpts(title="情感发布时间趋势", pos_top="2%"),
        legend_opts=opts.LegendOpts(pos_top="8%"),
        xaxis_opts=opts.AxisOpts(
            axislabel_opts=opts.LabelOpts(rotate=45),
            splitline_opts=opts.SplitLineOpts(is_show=True)
        ),
        yaxis_opts=opts.AxisOpts(name="评论数"),
        tooltip_opts=opts.TooltipOpts(trigger="axis"),
        datazoom_opts=[
            opts.DataZoomOpts(is_show=True, type_="slider", range_start=0, range_end=100, pos_bottom="5%"),
            opts.DataZoomOpts(is_show=True, type_="inside")
        ]
    )
    return wrap_html(line)


def generate_pie_chart(sentiments, labels_map):
    """
    生成情感分布饼图 HTML
    """
    color_map = {
        0: "#9B59B6", 1: "#7F8C8D", 2: "#E74C3C", 
        3: "#F1C40F", 4: "#3498DB", 5: "#2ECC71", 6: "#000000"
    }
    
    counts = Counter(sentiments)
    sorted_ids = sorted(counts.keys())
    data_pair = [(labels_map.get(k, str(k)), counts[k]) for k in sorted_ids]
    colors = [color_map.get(k, "#000000") for k in sorted_ids]
    
    pie = (
        Pie(init_opts=opts.InitOpts(theme=ThemeType.LIGHT, width="100%", height="450px"))
        .add("", data_pair, radius=["30%", "60%"], center=["50%", "55%"])
        .set_colors(colors)
        .set_global_opts(
            title_opts=opts.TitleOpts(title="评论情感整体分布", pos_top="5%", pos_left="center"),
            legend_opts=opts.LegendOpts(is_show=False)
        )
        .set_series_opts(label_opts=opts.LabelOpts(formatter="{b}: {c} ({d}%)"))
    )
    return wrap_html(pie)

def get_high_risk_comments(comments, sentiments, probs, labels_map):
    """
    提取高危评论
    """
    risk_labels = [0, 1, 4, 5]
    result = []
    
    for c, s, p in zip(comments, sentiments, probs):
        if s in risk_labels:
            score = max(p)
            label_name = labels_map.get(s, str(s))
            result.append([
                c.get('Username', 'Unknown'),
                label_name,
                f"{score:.2%}",
                c.get('Message', ''),
                c.get('Likes', 0),
                c.get('Time', '')
            ])
            
    result.sort(key=lambda x: x[4], reverse=True)
    df = pd.DataFrame(result, columns=["用户名", "预测情感", "置信度", "评论内容", "点赞数", "时间"])
    return df
