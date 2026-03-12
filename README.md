# 中文细粒度情感分析系统 (Chinese Sentiment Analysis Project)

## 项目简介
这是一个基于 **Roberta-wwm** 深度学习模型的中文细粒度情感分析系统。项目采用了渐进式预训练和微调策略，专注识别与区分6种核心情绪状态（恐惧 Fear、厌恶 Disgust、喜悦 Happiness、惊讶 Surprise、悲伤 Sadness、愤怒 Anger）。

该项目提供了可互动的 Web 演示界面 (UI) 并且提供了对应的训练和推理代码。

## 目录结构
主要的文件与文件夹功能如下：
- `app.py` : Gradio Web 交互应用主入口。用于启动本地网页界面体验模型能力。
- `requirements.txt` : 需安装的 Python 依赖包清单。
- `src/` : 模型核心源码目录。
  - `model.py` / `inference.py` : 模型搭建与推理前向过程。
  - `train.py` / `evaluate.py` : 训练模型与评估脚本。
  - `config.py` : 全局配置文件。
  - `dataset.py` : 数据集类的实现代码。
  - `loss.py` / `fgm.py` : 自定义损失函数和对抗训练 (FGM) 模块。
  - `utils.py` : 通用帮助功能。
- `tools/` : 数据清洗处理相关脚本（如构建不同来源的数据集并统一格式）。
- `saved_models/` : 存放训练好的模型权重文件的目录。
- `*.csv` / `*.txt` / `*.xml` : 原始及处理后的业务数据集样本。

---

## 运行指南

### 1. 准备/激活虚拟环境 (推荐)
本项目根目录下已存在名为 `.venv` 的虚拟环境目录。如果你使用的是 Windows 操作系统，可以直接在项目根目录（例如 `d:\biyesheji\bishe`）下的终端激活它：
```cmd
.\.venv\Scripts\activate
```
或 PowerShell (如遇到执行策略问题，请前缀以 `irm` 手段或赋予策略)：
```powershell
.\.venv\Scripts\Activate.ps1
```

*(如果虚拟环境无法使用，你也可以自行创建一个：`python -m venv .venv`)*

### 2. 安装项目依赖
如果未配置新环境，或之前未安装过依赖项，请在对应环境终端中执行如下命令：
```cmd
pip install -r requirements.txt
```
> **注意：** 该命令可能安装默认版本的 PyTorch。如果你需要使用 GPU 加速，请前往 [PyTorch 官网](https://pytorch.org/) 下载对应你电脑 CUDA 版本的专属安装命令进行覆盖安装。

### 3. 运行 Web 交互界面
依赖就绪后，在项目根目录运行 `app.py` 文件：
```cmd
python app.py
```
运行成功后，终端会提示如下信息：
```text
Running on local URL:  http://127.0.0.1:7863
```
在浏览器中打开 `http://127.0.0.1:7863` 即可进入情感分析系统 UI 界面进行文字预测测试。

### 4. 高级：训练模型
如果您需要基于新添加的数据或修改了模型结构（例如修改了 `src/config.py` 中的参数），可以执行训练脚本：
```cmd
python src/train.py
```
此命令会自动加载配置并在 `saved_models` 目录下保存微调过后的模型。

---

> **协议与声明**：本系统供学术与研究参考，所提供的数据样本如涉敏请遵守相应开源规则或进行隐私脱敏。
