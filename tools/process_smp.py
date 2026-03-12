import pandas as pd
import requests
import json
import os

# SMP2020 Mapping
# Labels in usual_train.txt are typically JSON or specific format.
# Let's assume it's a JSONL or CSV. 
# Search result said "usual_train.txt".
# Let's download it and inspect first, then Parse.

URL = "https://mirror.ghproxy.com/https://raw.githubusercontent.com/zcehy/HUSN/master/data/usual/usual_train.txt"
FILENAME = "smp2020_usual_train.txt"

def download_smp():
    print(f"Downloading {FILENAME}...")
    try:
        r = requests.get(URL, timeout=30)
        r.raise_for_status()
        with open(FILENAME, 'wb') as f:
            f.write(r.content)
        print("Download successful.")
        return True
    except Exception as e:
        print(f"Download failed: {e}")
        return False

def process_smp():
    if not os.path.exists(FILENAME):
        if not download_smp():
            return

    # Inspect file format (first few lines)
    with open(FILENAME, 'r', encoding='utf-8') as f:
        lines = f.readlines()[:5]
        print("Sample lines:", lines)
    
    # It seems to be JSON formatted lines: {"content": "...", "label": "..."}
    data = []
    
    # Mapping
    # Labels: happy, angry, sad, fear, surprise, neutral
    # Target: 0:Fear, 1:Disgust, 2:Optimism, 3:Surprise, 4:Gratitude, 5:Sadness, 6:Anger
    
    label_map = {
        'fear': 0,
        'angry': 6,
        'happy': 2, # Optimism
        'surprise': 3,
        'sad': 5,
        'neutral': -1 # Drop
    }
    
    with open(FILENAME, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                item = json.loads(line.strip())
                label = item.get('label')
                content = item.get('content')
                
                if label in label_map:
                    lid = label_map[label]
                    if lid != -1:
                        data.append({'label': lid, 'text': content})
            except:
                continue
                
    df = pd.DataFrame(data)
    print(f"Processed {len(df)} samples from SMP2020.")
    print(df['label'].value_counts())
    
    # Merge with existing? Or Rebuild? User said "Rebuild".
    # But SMP is missing 'Disgust'(1) and 'Gratitude'(4).
    # We MUST merge with SimplifyWeibo (has Disgust) to complete the dataset.
    
    # SimplifyWeibo (already merged in current weibo_senti.csv but that one is huge/imbalanced? No, we fixed it).
    # Let's load the FIXED weibo_senti.csv (SimplifyWeibo + Johnson)
    # And ADD SMP2020 to it.
    
    existing_file = 'weibo_senti.csv'
    if os.path.exists(existing_file):
        df_old = pd.read_csv(existing_file)
        print(f"Merging with existing {len(df_old)} samples.")
        df_final = pd.concat([df_old, df], ignore_index=True)
    else:
        df_final = df
        
    # Shuffle
    df_final = df_final.sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"Final Total: {len(df_final)}")
    df_final.to_csv('weibo_senti.csv', index=False)
    print("Saved to weibo_senti.csv")

if __name__ == "__main__":
    process_smp()
