import pandas as pd
import os

def check_dataset_compatibility():
    base_path = r"D:\biyesheji\bishe\datasets\neutral_data"
    existing_labels = {0: "Fear", 1: "Disgust", 2: "Happiness", 3: "Surprise", 4: "Sadness", 5: "Anger"}
    
    datasets = {
        "SMP2020-EWECT_v2": os.path.join(base_path, "SMP2020-EWECT_v2", "data", "raw", "usual_train.csv"),
        "CPED": os.path.join(base_path, "CPED", "data", "CPED", "train_split.csv"),
        "EmotionTalk": os.path.join(base_path, "EmotionTalk", "data", "train.csv"),
        "Chinese_Multi-Emotion_Dialogue_Dataset": os.path.join(base_path, "Chinese_Multi-Emotion_Dialogue_Dataset", "data.csv")
    }
    
    for name, path in datasets.items():
        if not os.path.exists(path):
            # Try to find other potential CSVs if usual_train.csv is not there
            dir_path = os.path.dirname(path)
            if os.path.exists(dir_path):
                csvs = [f for f in os.listdir(dir_path) if f.endswith('.csv')]
                if csvs: path = os.path.join(dir_path, csvs[0])
                else: 
                     print(f"No CSV found in {dir_path}")
                     continue
            else:
                print(f"Path not found: {path}")
                continue

        print(f"\n=== dataset: {name} ===")
        for enc in ['utf-8', 'gbk', 'utf-16']:
            try:
                # Use a small sample to avoid memory issues
                df = pd.read_csv(path, encoding=enc, nrows=100)
                print(f"Encoding: {enc}")
                print("Columns:", df.columns.tolist())
                # Find the label column (emotion, label, sentiment, etc.)
                label_col = next((c for c in df.columns if any(x in c.lower() for x in ['emotion', 'label', 'senti'])), None)
                if label_col:
                    unique_labels = pd.read_csv(path, encoding=enc, usecols=[label_col])[label_col].unique()
                    print(f"Unique Labels in '{label_col}':", unique_labels)
                
                # Find text column
                text_col = next((c for c in df.columns if any(x in c.lower() for x in ['text', 'message', 'content', 'sentence', 'utterance'])), None)
                if text_col:
                    print("Sample Text:", df[text_col].iloc[0])
                break
            except Exception as e:
                continue

if __name__ == "__main__":
    check_dataset_compatibility()
