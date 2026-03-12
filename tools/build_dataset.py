import pandas as pd
import os
import xml.etree.ElementTree as ET
import glob
import json

# Target Schema
# 0: Fear, 1: Disgust, 2: Optimism, 3: Surprise, 4: Gratitude, 5: Sadness, 6: Anger

def find_file(root_dir, pattern):
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for f in filenames:
            if pattern in f:
                return os.path.join(dirpath, f)
    return None

def parse_smp2020(file_path):
    print(f"Parsing SMP2020: {file_path}")
    data = []
    # Mapping: panic->0, angry->6, sad->5, surprise->3, joy->2, neutral->drop
    mapping = {
        'panic': 0, 'fear': 0, # "panic" or "fear"
        'angry': 6, 'anger': 6,
        'sad': 5, 'sadness': 5,
        'surprise': 3,
        'joy': 2, 'happy': 2, 'happiness': 2,
        'neutral': -1
    }
    
    # Try reading as JSONL, CSV, or TSV
    try:
        # Check extension
        if file_path.endswith('.json') or file_path.endswith('.txt'):
            # Try JSON per line first (common in SMP)
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line: continue
                    try:
                        item = json.loads(line)
                        label = item.get('label')
                        content = item.get('content')
                        if label and content:
                            if label in mapping:
                                lid = mapping[label]
                                if lid != -1:
                                    data.append({'label': lid, 'text': content})
                    except:
                        # Maybe it is not JSON?
                        pass
            
            if len(data) == 0:
                 # Try TSV/CSV if JSON failed
                 pass

        if len(data) == 0:
             # Try pandas read
             df = pd.read_csv(file_path, sep=None, engine='python')
             # Look for label/content columns
             label_col = next((c for c in df.columns if 'label' in c.lower()), None)
             text_col = next((c for c in df.columns if 'content' in c.lower() or 'text' in c.lower() or 'review' in c.lower()), None)
             
             if label_col and text_col:
                 for _, row in df.iterrows():
                     label = str(row[label_col]).lower()
                     content = row[text_col]
                     if label in mapping:
                        lid = mapping[label]
                        if lid != -1:
                            data.append({'label': lid, 'text': content})

    except Exception as e:
        print(f"Error parsing SMP: {e}")
        
    print(f"Loaded {len(data)} from SMP2020")
    return data

def parse_nlpcc(file_path):
    print(f"Parsing NLPCC: {file_path}")
    data = []
    # Mapping
    # Happiness/Like -> 2 (Optimism)
    # Anger -> 6, Sadness -> 5, Fear -> 0, Disgust -> 1, Surprise -> 3
    mapping = {
        'happiness': 2,
        'like': 2,
        'anger': 6,
        'sadness': 5,
        'fear': 0,
        'disgust': 1,
        'surprise': 3
    }
    
    try:
        tree = ET.parse(file_path)
        root = tree.getroot()
        # Handle standard NLPCC XML
        # <weibo> <sentence emotion="..."> ...
        for weibo in root.findall('.//weibo') + root.findall('weibo'):
            for sentence in weibo.findall('sentence'):
                emotion = sentence.get('emotion')
                if not emotion: emotion = sentence.get('emotion-1-type')
                
                text = sentence.text
                
                if emotion and text:
                    emotion = emotion.lower()
                    if emotion in mapping:
                        lid = mapping[emotion]
                        data.append({'label': lid, 'text': text})
                        
    except Exception as e:
        print(f"Error parsing NLPCC: {e}")
        
    print(f"Loaded {len(data)} from NLPCC 2014")
    return data

def build():
    corpus_dir = 'temp_corpus'
    if not os.path.exists(corpus_dir):
        print(f"Error: {corpus_dir} not found. Git clone didn't finish?")
        return

    # Find SMP file
    # Look for 'usual_train' or 'train.json' inside smp folder
    smp_file = find_file(corpus_dir, 'usual_train.txt')
    if not smp_file:
         smp_file = find_file(corpus_dir, 'train.tsv') # fallback
    
    # Find NLPCC file
    # Look for 'nlpcc2014.xml'
    nlpcc_file = find_file(corpus_dir, 'nlpcc2014.xml')
    if not nlpcc_file:
        # Check nested?
        nlpcc_file = find_file(corpus_dir, 'Training_data_for_Emotion_Classification.xml')

    all_data = []
    
    if smp_file:
        all_data.extend(parse_smp2020(smp_file))
    else:
        print("SMP2020 file not found in temp_corpus.")
        
    if nlpcc_file:
        all_data.extend(parse_nlpcc(nlpcc_file))
    else:
        print("NLPCC 2014 file not found in temp_corpus.")
        
    if len(all_data) == 0:
        print("No data loaded. Check 'temp_corpus' content.")
        # Debug list files
        for root, dirs, files in os.walk(corpus_dir):
            for name in files:
                print(os.path.join(root, name))
        return

    df = pd.DataFrame(all_data)
    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"Total merged size: {len(df)}")
    print(df['label'].value_counts().sort_index())
    
    output_file = 'weibo_senti.csv'
    df.to_csv(output_file, index=False)
    print(f"Saved to {output_file}")

if __name__ == "__main__":
    build()
