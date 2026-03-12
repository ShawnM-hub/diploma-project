import pandas as pd
from datasets import load_dataset
import os

# Target Mapping
# 0: Fear, 1: Disgust, 2: Optimism, 3: Surprise, 4: Gratitude, 5: Sadness, 6: Anger

# SimplifyWeibo Mapping
# 0: joy -> Optimism (2)
# 1: anger -> Anger (6)
# 2: disgust -> Disgust (1)
# 3: sadness -> Sadness (5)

def process_weibo():
    print("Loading SimplifyWeibo_4_moods...")
    try:
        ds = load_dataset("dirtycomputer/simplifyweibo_4_moods")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    # Extract data
    # Dataset structure usually has 'train' split
    data_list = []
    
    # We will take a subset if it's too large, or use all if feasible.
    # Total is ~360k. Let's take 50,000 for a balanced but large training set.
    # Or ask user? Let's take 50k first.
    
    count = 0
    MAX_SAMPLES = 50000 
    
    if 'train' in ds:
        iterable = ds['train'].shuffle(seed=42)
    else:
        iterable = ds['train'].shuffle(seed=42) # Default
        
    for item in iterable:
        label = item['label']
        text = item['review'] # HuggingFace viewer shows 'review' as text column
        
        new_label = -1
        if label == 0: new_label = 2 # Joy -> Optimism
        elif label == 1: new_label = 6 # Anger -> Anger
        elif label == 2: new_label = 1 # Disgust -> Disgust
        elif label == 3: new_label = 5 # Sadness -> Sadness
        
        if new_label != -1:
            data_list.append({'label': new_label, 'text': text})
            count += 1
            if count >= MAX_SAMPLES:
                break
    
    df_weibo = pd.DataFrame(data_list)
    print(f"Loaded {len(df_weibo)} samples from Weibo.")
    
    # Load Johnson Data
    johnson_file = 'johnson_data.csv'
    if os.path.exists(johnson_file):
        df_johnson = pd.read_csv(johnson_file)
        print(f"Loaded {len(df_johnson)} samples from Johnson.")
        
        # Merge: Weibo + Johnson
        df_final = pd.concat([df_weibo, df_johnson], ignore_index=True)
    else:
        print("Johnson data not found, using only Weibo data.")
        df_final = df_weibo
        
    # Shuffle
    df_final = df_final.sample(frac=1).reset_index(drop=True)
    
    print(f"Total merged samples: {len(df_final)}")
    print("Label Distribution:")
    print(df_final['label'].value_counts())
    
    df_final.to_csv('weibo_senti.csv', index=False)
    print("Saved to weibo_senti.csv")

if __name__ == "__main__":
    process_weibo()
