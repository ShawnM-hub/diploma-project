import pandas as pd
from datasets import load_dataset
import random
import os

# Target Mapping (Config.py)
# 0:Fear, 1:Disgust, 2:Optimism, 3:Surprise, 4:Gratitude, 5:Sadness, 6:Anger

# Source Mapping (Johnson8187)
# 0: Neutral -> DROP
# 1: Concerned -> Fear (0)
# 2: Happy -> Optimism (2)
# 3: Angry -> Anger (6)
# 4: Sad -> Sadness (5)
# 5: Questioning -> Surprise (3) (Weak map) or Drop
# 6: Surprised -> Surprise (3)
# 7: Disgusted -> Disgust (1)

def process_johnson():
    print("Downloading Johnson8187/Chinese-Emotion dataset...")
    try:
        ds = load_dataset("Johnson8187/Chinese_Multi-Emotion_Dialogue_Dataset")
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        return

    # Combine train/test if split
    new_data = []
    
    # Iterate over all splits (train, validation, test)
    for split in ds.keys():
        print(f"Processing split: {split}")
        # Debug: Print first item to see structure
        if len(ds[split]) > 0:
            print(f"Sample item from {split}: {ds[split][0]}")
            
        for item in ds[split]:
            label = None
            text = None
            
            # Extract Label (Key: 'emotion')
            if 'emotion' in item:
                label = item['emotion']
            elif 'label' in item:
                label = item['label']
            
            # Extract Text (Key: 'text' or 'utterance')
            if 'text' in item:
                text = item['text']
            elif 'utterance' in item: # Often used in dialogue datasets
                text = item['utterance']
            elif 'content' in item:
                text = item['content']
                
            if label is None or text is None:
                continue
            
            new_label = -1
            
            # Mapping from Traditional Chinese Strings to IDs
            # 0:Fear, 1:Disgust, 2:Optimism, 3:Surprise, 4:Gratitude, 5:Sadness, 6:Anger
            
            if '開心' in label: # Happy
                new_label = 2 # Optimism
            elif '憤怒' in label: # Angry
                new_label = 6 # Anger
            elif '悲傷' in label or '難過' in label: # Sad
                new_label = 5 # Sadness
            elif '驚奇' in label: # Surprised
                new_label = 3 # Surprise
            elif '疑問' in label: # Questioning
                new_label = 3 # Surprise (Merge)
            elif '厭惡' in label: # Disgusted
                new_label = 1 # Disgust
            elif '關切' in label: # Concerned
                new_label = 0 # Fear (Approximate)
            elif '平淡' in label: # Neutral
                continue # Drop
            
            if new_label != -1:
                new_data.append({'label': new_label, 'text': text})
    
    new_df = pd.DataFrame(new_data)
    print(f"New data count: {len(new_df)}")
    
    # Merge with existing file
    existing_file = 'weibo_senti.csv'
    if os.path.exists(existing_file):
        try:
            existing_df = pd.read_csv(existing_file)
            print(f"Found existing dataset with {len(existing_df)} samples.")
            
            # Ensure columns match
            if 'label' in existing_df.columns and 'text' in existing_df.columns:
                 # Check if 'label' is int
                 existing_df['label'] = existing_df['label'].astype(int)
                 
                 combined_df = pd.concat([existing_df, new_df], ignore_index=True)
                 print(f"Merged dataset count: {len(combined_df)}")
                 
                 # Save
                 combined_df.to_csv(existing_file, index=False)
                 print(f"Successfully merged and saved to {existing_file}")
            else:
                print("Existing file format incorrect (missing label/text columns). Aborting merge to prevent data loss.")
        except Exception as e:
            print(f"Error reading existing file: {e}")
    else:
        print("Existing file not found. Creating new file.")
        new_df.to_csv(existing_file, index=False)

    
    # Handle missing "Gratitude" (4)
    # This dataset has no gratitude. We can leave it as 0 samples (model won't predict it) 
    # or generate mock ones from Optimism? Let's leave it empty for correctness.
    
    # print("Label distribution:")
    # print(df['label'].value_counts())
    
    # df.to_csv('weibo_senti.csv', index=False)
    # print("Saved to weibo_senti.csv")

if __name__ == "__main__":
    process_johnson()
