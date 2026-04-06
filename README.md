# 面向中文社交媒体评论的情感分析与可视化系统

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c.svg)
![Gradio](https://img.shields.io/badge/UI-Gradio-ff69b4.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

本项目是基于 **RoBERTa-wwm** 深度学习模型的中文细粒度情感分析与舆情监测系统。基于海量中文社交媒体评论（重点支持B站视频评论自动抓取），系统能够自动提取并分析文本中的细粒度情感状态，并通过Web可视化界面进行直观呈现。本项目为2026届相关毕业设计（论文）的工程实现。

## ✨ 核心功能 (Features)

- 💡 **跨模态舆情监测**：直接输入B站视频链接（BVID），系统将自动抓取最新/最热评论并完成端到端的情感倾向分析。
- 🎯 **细粒度情感分类**：支持 7 种核心情绪状态的精细化预测（恐惧、厌恶、喜悦、惊讶、悲伤、愤怒、中性）。
- 📊 **多维数据可视化**：基于 ECharts / Pyecharts，自动生成情感词云图 (TF-IDF)、情感占比分布饼图及情感时间演化趋势折线图。
- ⚠️ **高危言论锁定**：利用预测置信度与模型判断，构建负面风险言论预警列表，并支持按热度/点赞量排序。
- 📂 **离线分析与历史追溯**：内置 SQLite 轻量级数据库，持久化存储分析结果与特征向量，支持关键词过滤与多分类组合筛选。

## 🧠 技术架构 (Architecture)

**算法模型层**
- 基座模型：采用全词掩码的 `RoBERTa-wwm`（基于中文优化的BERT进阶结构）作为基础编码器。
- 模型优化：
  - **Multi-Sample Dropout**：在分类头采用多次随机失活集成机制，提升模型泛化能力防过拟合。
  - **Focal Loss**：采用重加权损失函数，有效应对真实网络环境中各情感类别样本数量严重不平衡（长尾分布）的问题。
  - **AdamW + Linear Warmup**：使用带权重衰减的优化器及线性学习率预热策略保证收敛过程平稳。

**系统工程层**
- 后端：Python、PyTorch、Transformers
- 前端交互：Gradio 响应式 Web 框架
- 数据流转：SQLite3、Pandas
- 数据可视化：Gradio HTML集成图表库 (ECharts)

## 📁 目录结构

```text
.
├── app.py                  # Gradio Web 交互应用主入口 (核心UI启动点)
├── bilibili_comments.py    # B站评论异步抓取与元数据解析爬虫
├── data.db                 # SQLite本地化数据库(自动生成)
├── requirements.txt        # Python 依赖清单
├── src/                    # 核心代码域
│   ├── model.py            # 分类器及基础网络架构 (含Dropout策略等)
│   ├── train.py            # 训练脚本 (含Focal Loss、Warmup及早停机制)
│   ├── inference.py        # 模型推理封装组件
│   ├── visualize.py        # 图表生成引擎(Wordcloud, Pie, TrendCharts)
│   ├── db.py               # SQLite 数据库ORM与持久化操控
│   ├── dataset.py          # 自定义 Dataset、Dataloader 与数据迭代封装
│   ├── loss.py             # 自定义损失函数
│   ├── config.py           # 全局环境及超参配置文件
│   └── utils.py            # 工具类(随机种子、性能指标Metric计算等)
├── tools/                  # 批处理或脱敏工具集
├── datasets/               # 存放训练文本及格式化数据
└── saved_models/           # 训练导出的高优权重 (.pt)
```

## 🚀 安装与运行

### 1. 环境准备

推荐使用 Conda 或 venv 创建虚拟环境。执行下方命令安装所需的第三方依赖库：

```bash
pip install -r requirements.txt
```

### 2. 启动可视化系统

若您只需要体验端到端的情感分析及舆情监测系统，直接运行根目录的 `app.py`：

```bash
python app.py
```
> 服务器默认将在本地 `http://127.0.0.1:7863` 启动监听（若端口冲突将自动分配端口）。直接在浏览器打开链接即可体验。

### 3. 模型训练及验证 (进阶)

若您希望通过自有数据集重新微调模型权重：
1. 确保在 `src/config.py` 中配置好了对应的数据集路径、EPOCHS、LEARNING_RATE 与 样本类别树。
2. 运行模型训练进程：
```bash
python src/train.py
```
> 系统在训练过程中将自动执行 Early Stopping 策略，并保存 Macro-F1 最高的最优模型。

## 📜 许可证 (License)

This project is licensed under the MIT License - see the LICENSE file for details.
