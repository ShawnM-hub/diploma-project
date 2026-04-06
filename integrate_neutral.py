import pandas as pd
import os

def integrate_neutral_data():
    base_path = r"D:\biyesheji\bishe\datasets\neutral_data"
    existing_csv = r"D:\biyesheji\bishe\weibo_senti.csv"
    output_csv = r"D:\biyesheji\bishe\weibo_senti_v2.csv"
    
    neutral_samples = []
    
    # 1. 提取 SMP2020 中的中性样本
    # 注意：SMP2020 镜像可能有多个，这里尝试 Usual 数据集
    smp_path = os.path.join(base_path, "SMP2020-EWECT_v2", "data", "usual_train.csv")
    if os.path.exists(smp_path):
        print(f"Reading SMP2020 from {smp_path}")
        smp_df = pd.read_csv(smp_path)
        # SMP2020 labels: neutral, happy, angry, sad, fear, surprise
        # Text column is 'content'
        if 'label' in smp_df.columns and 'content' in smp_df.columns:
            smp_neutral = smp_df[smp_df['label'] == 'neutral'][['content']].rename(columns={'content': 'text'})
            smp_neutral['label'] = 6
            neutral_samples.append(smp_neutral)
            print(f"Added {len(smp_neutral)} samples from SMP2020.")
        else:
            print(f"SMP2020 columns mismatch: {smp_df.columns.tolist()}")

    # 2. 提取 CPED 中的中性样本
    cped_path = os.path.join(base_path, "CPED", "data", "CPED", "train_split.csv")
    if os.path.exists(cped_path):
        print(f"Reading CPED from {cped_path}")
        cped_df = pd.read_csv(cped_path)
        # CPED columns: Utterance, Emotion (neutral, ...)
        if 'Emotion' in cped_df.columns and 'Utterance' in cped_df.columns:
            cped_neutral = cped_df[cped_df['Emotion'] == 'neutral'][['Utterance']].rename(columns={'Utterance': 'text'})
            cped_neutral['label'] = 6
            neutral_samples.append(cped_neutral)
            print(f"Added {len(cped_neutral)} samples from CPED.")
        else:
             print(f"CPED columns mismatch: {cped_df.columns.tolist()}")
        
    if not neutral_samples:
        print("No neutral samples found in new datasets!")
        # return
        
    # 3. 读取现有数据
    print(f"Reading existing data: {existing_csv}")
    existing_df = pd.read_csv(existing_csv)
    
    # 4. 合并并保存
    if neutral_samples:
        all_neutral = pd.concat(neutral_samples, ignore_index=True)
        combined_df = pd.concat([existing_df, all_neutral], ignore_index=True)
    else:
        combined_df = existing_df
        
    # Shuffle
    combined_df = combined_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    combined_df.to_csv(output_csv, index=False, encoding='utf-8')
    print(f"Integration complete! Total samples: {len(combined_df)}")
    print(f"Saved to {output_csv}")
    
    print("\nClass distribution:")
    print(combined_df['label'].value_counts().sort_index())

if __name__ == "__main__":
    integrate_neutral_data()
