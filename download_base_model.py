import os
import torch
from transformers import BertTokenizer, BertModel

def download_base_model():
    model_name = "hfl/chinese-roberta-wwm-ext"
    save_path = os.path.join("saved_models", "chinese-roberta-wwm-ext")
    
    # 强制开启镜像加速 (针对国内环境)
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    
    print(f"[*] 准备从镜像下载基础模型: {model_name}")
    print(f"[*] 保存路径: {os.path.abspath(save_path)}")
    
    os.makedirs(save_path, exist_ok=True)
    
    try:
        # 下载分词器
        print("[1/2] 正在下载 Tokenizer 文件...")
        tokenizer = BertTokenizer.from_pretrained(model_name)
        tokenizer.save_pretrained(save_path)
        print("    [OK] Tokenizer 下载并保存成功。")
        
        # 下载基础模型权重和配置
        print("[2/2] 正在下载 Model Configuration & Weights (可能需要几分钟)...")
        model = BertModel.from_pretrained(model_name)
        model.save_pretrained(save_path)
        print("    [OK] Model 文件下载并保存成功。")
        
        print("\n[✔] 所有离线基础文件已就绪！")
        print(f"请确保 '{save_path}' 文件夹中包含以下文件:")
        for f in os.listdir(save_path):
            print(f"  - {f}")
            
    except Exception as e:
        print(f"\n[✘] 下载出错: {str(e)}")
        print("由于 Hugging Face 访问不稳定，请尝试在有网环境手动下载或检查网络连接。")

if __name__ == "__main__":
    download_base_model()
