import pandas as pd
import os
import re

# 尝试导入繁简转换工具
try:
    import zhconv
    def t2s(text):
        if not isinstance(text, str): return text
        return zhconv.convert(text, 'zh-cn')
except ImportError:
    print("Warning: zhconv not found.")
    def t2s(text):
        return text

def safe_read_csv(path):
    for enc in ['utf-8', 'gbk', 'utf-16', 'gb18030']:
        try:
            return pd.read_csv(path, encoding=enc)
        except:
            continue
    raise ValueError(f"Could not read {path} with common encodings.")

def integrate_all_data():
    base_path = r"D:\biyesheji\bishe\datasets\neutral_data"
    existing_csv = r"D:\biyesheji\bishe\weibo_senti_v2.csv"
    output_csv = r"D:\biyesheji\bishe\weibo_senti_v3.csv"
    
    all_dfs = []
    
    # 1. 读取基础数据 (已经是 v2 了)
    print(f"Loading existing data: {existing_csv}")
    df_base = safe_read_csv(existing_csv)
    all_dfs.append(df_base)

    # 2. SMP2020-EWECT_v2 (Usual)
    smp_path = os.path.join(base_path, "SMP2020-EWECT_v2", "data", "usual_train.csv")
    if os.path.exists(smp_path):
        print("Processing SMP2020-EWECT_v2...")
        df = safe_read_csv(smp_path)
        mapping = {
            'fear': 0, 'disgust': 1, 'happy': 2, 'surprise': 3, 'sad': 4, 'angry': 5, 'neutral': 6
        }
        df['label_id'] = df['label'].map(mapping)
        df = df.dropna(subset=['label_id'])
        txt_col = 'content' if 'content' in df.columns else 'text'
        df = df[[txt_col, 'label_id']].rename(columns={txt_col: 'text', 'label_id': 'label'})
        all_dfs.append(df)

    # 3. 对话数据集 (繁体)
    dialog_path = os.path.join(base_path, "Chinese_Multi-Emotion_Dialogue_Dataset", "data.csv")
    if os.path.exists(dialog_path):
        print("Processing Multi-Emotion Dialogue Dataset...")
        df = safe_read_csv(dialog_path)
        mapping = {
            '開心語調': 2, '關切語調': 2,
            '憤怒語調': 5,
            '驚奇語調': 3,
            '悲傷語調': 4,
            '厭惡語調': 1,
            '平淡語氣': 6, '疑問語調': 6
        }
        # 繁简转化
        df['text'] = df['text'].apply(t2s)
        df['label_id'] = df['emotion'].map(mapping)
        df = df.dropna(subset=['label_id'])
        all_dfs.append(df[['text', 'label_id']].rename(columns={'label_id': 'label'}))

    # 4. CPED
    cped_path = os.path.join(base_path, "CPED", "data", "CPED", "train_split.csv")
    if os.path.exists(cped_path):
        print("Processing CPED...")
        df = safe_read_csv(cped_path)
        mapping = {
            'neutral': 6, 'happy': 2, 'angry': 5, 'sad': 4, 'fear': 0, 'surprise': 3, 'disgust': 1,
            'depressed': 4, 'anxious': 0, 'disappointed': 4
        }
        df['label_id'] = df['Emotion'].map(mapping)
        df = df.dropna(subset=['label_id'])
        df = df[['Utterance', 'label_id']].rename(columns={'Utterance': 'text', 'label_id': 'label'})
        all_dfs.append(df)

    # 合并
    print("Merging datasets...")
    final_df = pd.concat(all_dfs, ignore_index=True)
    
    # 5. 去重
    old_len = len(final_df)
    final_df['text_clean'] = final_df['text'].str.strip()
    final_df = final_df.drop_duplicates(subset=['text_clean'], keep='first')
    final_df = final_df.drop(columns=['text_clean'])
    new_len = len(final_df)
    print(f"Removed {old_len - new_len} duplicate records.")

    # 打乱
    final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # 强制将 label 转为 int
    final_df['label'] = final_df['label'].astype(int)
    
    # 保存
    final_df.to_csv(output_csv, index=False, encoding='utf-8')
    print(f"Final dataset saved to {output_csv}. Total samples: {new_len}")
    print("\nClass distribution:")
    print(final_df['label'].value_counts().sort_index())

if __name__ == "__main__":
    integrate_all_data()
