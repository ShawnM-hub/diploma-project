import pandas as pd
import os

def check_csv(file_path):
    print(f"--- Checking {file_path} ---")
    try:
        # Try different encodings
        for enc in ['utf-8', 'gbk', 'gb18030']:
            try:
                df = pd.read_csv(file_path, encoding=enc)
                print(f"Success with {enc}")
                print("Columns:", df.columns.tolist())
                print("Unique labels:", df['label'].unique() if 'label' in df.columns else "N/A")
                print("First 5 rows:")
                print(df.head())
                return df
            except:
                continue
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
    return None

if __name__ == "__main__":
    check_csv(r"D:\biyesheji\bishe\weibo_senti.csv")
    check_csv(r"D:\biyesheji\bishe\johnson_data.csv")
    check_csv(r"D:\biyesheji\bishe\train2014.csv")
