import jieba
import pandas as pd
from collections import Counter, defaultdict
from pyecharts import options as opts
from pyecharts.charts import WordCloud, Line, Pie, Grid
from pyecharts.globals import ThemeType
import datetime

def wrap_html(chart):
    """
    将 Pyecharts 渲染的 HTML 嵌入到适合 Gradio HTML 组件的包裹里
    """
    html_content = chart.render_embed()
    # Pyecharts render_embed() returns a simple div with JS,
    # In some Grado versions it requires a full HTML document if scripts fail to load.
    # An alternative is iframe with srcdoc.
    # We will wrap it in an iframe to assure isolation and script execution.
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
        5: "#2ECC71"    # Anger 愤怒 — 绿色
    }
    import os
    
    # 尝试加载百度停用词表
    stopwords_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "baidu_stopwords.txt")
    WORDS_IGNORE = set()
    if os.path.exists(stopwords_path):
        with open(stopwords_path, "r", encoding="utf-8") as f:
            WORDS_IGNORE = set([word.strip() for word in f.readlines()])
            
    # 如果停用词表不存在或为空，提供基础兜底
    if not WORDS_IGNORE:
        WORDS_IGNORE = {'可以', '这个', '没有', '就是', '还是', '我们', '你们', '他们', '什么', '怎么', '觉得', '真的', '一个', '这么', '那么', '出来', '所以', '这', '那', '就', '都', '啊', '了', '吧', '呢'}
    else:
        # 将一些额外的自定义词也强行加入
        WORDS_IGNORE.update(['视频', '大家', '现在', '不是', '其实', '这种', '时候', '知道', '看到', '这样', '然后', '自己', '感觉', '很多', '还是', '因为', '觉得', '不过', '但是'])
    
    # 按情感汇总词
    word_sentiment_counts = defaultdict(lambda: defaultdict(int))
    import re
    
    for text, sentiment in zip(texts, sentiments):
        # 剔除网名和 at 引用
        text = re.sub(r'回复\s*@.*?:', '', text)
        text = re.sub(r'@\S+', '', text)
        # 仅保留中文、英文和数字进行分词，允许如 y2k, hhh 等英文词
        clean_text = ''.join(re.findall(r'[\u4e00-\u9fa5a-zA-Z0-9]+', text))
        words = jieba.lcut(clean_text)
        words = [w for w in words if len(w) > 1 and w not in WORDS_IGNORE]
        for w in words:
            word_sentiment_counts[w][sentiment] += 1
            
    # 计算所有词的全局合并频数
    overall_counts = {word: sum(counts.values()) for word, counts in word_sentiment_counts.items()}
    # 获取全部文本中出现次数最多的前 100 个词
    top_words = sorted(overall_counts.items(), key=lambda x: x[1], reverse=True)[:100]
    
    all_data = []
    
    # 集中归纳所有词频与特有颜色，并入一层 data，防止多个 add() 系列产生的重叠现象
    for word, total_count in top_words:
        # 该词最倾向于哪种预测情感（票数最高的那个类）
        dominant_sentiment = max(word_sentiment_counts[word].items(), key=lambda x: x[1])[0]
        color = color_map.get(dominant_sentiment, "black")
        
        all_data.append({
            "name": word,
            "value": total_count,
            "textStyle": {"color": color}
        })
            
    c = WordCloud(init_opts=opts.InitOpts(theme=ThemeType.LIGHT, width="100%", height="450px"))
    
    c.add(
        series_name="分类关联词",
        data_pair=[("placeholder", 1)],
        word_size_range=[14, 72]
    )
    
    import random
    random.shuffle(all_data)

    # 底层覆盖：纯水平排列、填满矩形
    series_opt = c.options.get("series")[0]
    series_opt["data"] = all_data
    series_opt["rotationRange"] = [0, 0]
    series_opt["rotationStep"] = 0
    series_opt["width"] = "95%"
    series_opt["height"] = "90%"
    series_opt["left"] = "center"
    series_opt["top"] = "center"
    series_opt["gridSize"] = 6
    series_opt["shape"] = "square"
    series_opt["drawOutOfBound"] = False
        
    c.set_global_opts(
        title_opts=opts.TitleOpts(title="情感词频分布", pos_left="center"),
        tooltip_opts=opts.TooltipOpts(is_show=True),
        legend_opts=opts.LegendOpts(
            is_show=True, 
            pos_bottom="2%", 
            pos_left="center", 
            orient="horizontal"
        )
    )
    
    # 手动注入图例序列：直接修改 options 字典以绕过 WordCloud.add 的限制
    for sentiment_id, color in sorted(color_map.items()):
        label_name = labels_map.get(sentiment_id, str(sentiment_id))
        # 1. 在图例数据中注册
        if label_name not in c.options["legend"][0]["data"]:
            c.options["legend"][0]["data"].append(label_name)
        
        # 2. 注入一个空的辅助序列用于承载图例颜色
        dummy_series = {
            "type": "pie", # 使用 pie 类型，它是地理/坐标无关的，不会报错
            "name": label_name,
            "radius": 0, # 不显示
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
    # 按小时聚合
    df['hour'] = df['time'].dt.floor('h')
    
    # 按照情感分类统计每小时数量
    pivot_df = df.groupby(['hour', 'sentiment']).size().unstack(fill_value=0)
    
    hours_str = [h.strftime('%m-%d %H:%M') for h in pivot_df.index]
    
    # 统一颜色映射 (同步更新)
    color_map = {
        0: "#9B59B6", 1: "#7F8C8D", 2: "#E74C3C", 
        3: "#F1C40F", 4: "#3498DB", 5: "#2ECC71"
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
            color=color # 设置线条颜色
        )
        
    line.set_global_opts(
        title_opts=opts.TitleOpts(title="情感发布时间趋势", pos_top="2%"),
        legend_opts=opts.LegendOpts(pos_top="8%"),
        xaxis_opts=opts.AxisOpts(axislabel_opts=opts.LabelOpts(rotate=45)),
        yaxis_opts=opts.AxisOpts(name="评论数"),
        tooltip_opts=opts.TooltipOpts(trigger="axis")
    )
    return wrap_html(line)


def generate_pie_chart(sentiments, labels_map):
    """
    生成情感分布饼图 HTML
    """
    # 定义和词云一致的颜色映射
    color_map = {
        0: "#9B59B6", 1: "#7F8C8D", 2: "#E74C3C", 
        3: "#F1C40F", 4: "#3498DB", 5: "#2ECC71"
    }
    
    counts = Counter(sentiments)
    # 按 ID 排序构建 data_pair，以便颜色按顺序对应
    sorted_ids = sorted(counts.keys())
    data_pair = [(labels_map.get(k, str(k)), counts[k]) for k in sorted_ids]
    colors = [color_map.get(k, "#000000") for k in sorted_ids]
    
    pie = (
        Pie(init_opts=opts.InitOpts(theme=ThemeType.LIGHT, width="100%", height="450px"))
        .add("", data_pair, radius=["30%", "60%"], center=["50%", "55%"])
        .set_colors(colors)  # 应用统一颜色
        .set_global_opts(
            title_opts=opts.TitleOpts(title="评论情感整体分布", pos_top="5%", pos_left="center"),
            legend_opts=opts.LegendOpts(is_show=False) # 隐藏饼图图例
        )
        .set_series_opts(label_opts=opts.LabelOpts(formatter="{b}: {c} ({d}%)"))
    )
    return wrap_html(pie)

def get_high_risk_comments(comments, sentiments, probs, labels_map):
    """
    提取高危评论并返回 DataFrame 以供 Gradio 展示
    高危: Fear, Disgust, Sadness, Anger (0, 1, 4, 5) 且置信度较高
    """
    risk_labels = [0, 1, 4, 5]
    result = []
    
    for c, s, p in zip(comments, sentiments, probs):
        if s in risk_labels:
            # 找到对应最高极性分并记录
            score = max(p)
            label_name = labels_map.get(s, str(s))
            result.append([
                c['Username'],
                label_name,
                f"{score:.2%}",
                c['Message'],
                c['Likes'],
                c['Time']
            ])
            
    # 按点赞数排序
    result.sort(key=lambda x: x[4], reverse=True)
    df = pd.DataFrame(result, columns=["用户名", "预测情感", "置信度", "评论内容", "点赞数", "时间"])
    return df
