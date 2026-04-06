import pandas as pd
import os

# Update the script to check the newly downloaded datasets
def check_new_datasets():
    base_path = r"D:\biyesheji\bishe\datasets\neutral_data"
    files_to_check = [
        os.path.join(base_path, "Chinese_Multi-Emotion_Dialogue_Dataset", "data.csv"),
    ]
    
    for file_path in files_to_check:
        if not os.path.exists(file_path):
            print(f"File not found: {file_path}")
            continue
            
        print(f"\n--- Checking {file_path} ---")
        for enc in ['utf-8', 'gbk', 'utf-16']:
            try:
                df = pd.read_csv(file_path, encoding=enc)
                print(f"Success with {enc}")
                print("Columns:", df.columns.tolist())
                if 'emotion' in df.columns:
                    print("Unique emotions:", df['emotion'].unique())
                elif 'label' in df.columns:
                    print("Unique labels:", df['label'].unique())
                print(df.head(10))
                break
            except:
                continue

if __name__ == "__main__":
    check_new_datasets()
