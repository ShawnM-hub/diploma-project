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
    # 颜色映射字典
    color_map = {
        0: "purple",   # Fear 恐惧
        1: "brown",    # Disgust 厌恶
        2: "red",      # Happiness 喜悦
        3: "orange",   # Surprise 惊讶
        4: "gray",     # Sadness 悲伤
        5: "blue"      # Anger 愤怒
    }
    
    WORDS_IGNORE = {'可以', '这个', '没有', '就是', '还是', '我们', '你们', '他们', '什么', '怎么', '觉得'}
    
    # 按情感汇总词
    words_by_sentiment = defaultdict(list)
    
    for text, sentiment in zip(texts, sentiments):
        words = jieba.lcut(text)
        words = [w for w in words if len(w) > 1 and w not in WORDS_IGNORE]
        words_by_sentiment[sentiment].extend(words)
        
    c = WordCloud(init_opts=opts.InitOpts(theme=ThemeType.LIGHT, width="100%", height="450px"))
    
    # 逐个情感加入词云，每种情感取前20个高频词
    for sentiment_id, words in words_by_sentiment.items():
        if not words:
            continue
        counts = Counter(words).most_common(20)
        label_name = labels_map.get(sentiment_id, str(sentiment_id)).split(' ')[0]
        color = color_map.get(sentiment_id, "black")
        
        c.add(
            series_name=label_name,
            data_pair=counts,
            word_size_range=[15, 60],
            textstyle_opts=opts.TextStyleOpts(color=color)
        )
        
    c.set_global_opts(
        title_opts=opts.TitleOpts(title="情感词频 (不同颜色代表不同情感极性)"),
        tooltip_opts=opts.TooltipOpts(is_show=True)
    )
    return wrap_html(c)


def generate_trend_line(times, sentiments, labels_map):
    """
    生成情感随时间变化的折线图 HTML
    """
    df = pd.DataFrame({'time': pd.to_datetime(times), 'sentiment': sentiments})
    # 按小时聚合
    df['hour'] = df['time'].dt.floor('H')
    
    # 按照情感分类统计每小时数量
    pivot_df = df.groupby(['hour', 'sentiment']).size().unstack(fill_value=0)
    
    hours_str = [h.strftime('%m-%d %H:%M') for h in pivot_df.index]
    
    line = Line(init_opts=opts.InitOpts(theme=ThemeType.LIGHT, width="100%", height="450px"))
    line.add_xaxis(hours_str)
    
    for col in pivot_df.columns:
        label_name = labels_map.get(col, f"Label {col}")
        # 去取前面的英文名
        label_name = label_name.split(' ')[0]
        line.add_yaxis(label_name, pivot_df[col].tolist(), is_smooth=True, label_opts=opts.LabelOpts(is_show=False))
        
    line.set_global_opts(
        title_opts=opts.TitleOpts(title="情感发布时间趋势"),
        xaxis_opts=opts.AxisOpts(axislabel_opts=opts.LabelOpts(rotate=45)),
        yaxis_opts=opts.AxisOpts(name="评论数"),
        tooltip_opts=opts.TooltipOpts(trigger="axis")
    )
    return wrap_html(line)


def generate_pie_chart(sentiments, labels_map):
    """
    生成情感分布饼图 HTML
    """
    counts = Counter(sentiments)
    data_pair = [(labels_map.get(k, str(k)), v) for k, v in counts.items()]
    
    pie = (
        Pie(init_opts=opts.InitOpts(theme=ThemeType.LIGHT, width="100%", height="450px"))
        .add("", data_pair, radius=["30%", "65%"])
        .set_global_opts(
            title_opts=opts.TitleOpts(title="评论情感整体分布"),
            legend_opts=opts.LegendOpts(orient="vertical", pos_top="15%", pos_left="2%")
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
