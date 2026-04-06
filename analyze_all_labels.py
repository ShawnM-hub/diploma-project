import pandas as pd
import os

def analyze_all_labels():
    base_path = r"D:\biyesheji\bishe\datasets\neutral_data"
    
    datasets = {
        "SMP2020-EWECT_v2": os.path.join(base_path, "SMP2020-EWECT_v2", "data", "usual_train.csv"),
        "CPED": os.path.join(base_path, "CPED", "data", "CPED", "train_split.csv"),
        "EmotionTalk": os.path.join(base_path, "EmotionTalk", "data", "train.csv"),
        "Chinese_Multi-Emotion_Dialogue_Dataset": os.path.join(base_path, "Chinese_Multi-Emotion_Dialogue_Dataset", "data.csv")
    }
    
    output_report = []

    for name, path in datasets.items():
        if not os.path.exists(path):
            dir_path = os.path.dirname(path)
            if os.path.exists(dir_path):
                csvs = [f for f in os.listdir(dir_path) if f.endswith('.csv')]
                if csvs: path = os.path.join(dir_path, csvs[0])
                else: continue
            else: continue

        for enc in ['utf-8', 'gbk', 'utf-16']:
            try:
                # Read all to get full label count
                df = pd.read_csv(path, encoding=enc)
                label_col = next((c for c in df.columns if any(x in c.lower() for x in ['emotion', 'label', 'senti'])), None)
                if label_col:
                    counts = df[label_col].value_counts().to_dict()
                    output_report.append({
                        "dataset": name,
                        "label_column": label_col,
                        "labels": counts
                    })
                break
            except:
                continue
                
    for entry in output_report:
        print(f"\n--- {entry['dataset']} ---")
        for label, count in entry['labels'].items():
            print(f"  {label}: {count}")

if __name__ == "__main__":
    analyze_all_labels()
