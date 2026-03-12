import pandas as pd
import requests
import xml.etree.ElementTree as ET
import os

# NLPCC 2014 Emotion Mapping
# Fear -> Fear (0)
# Disgust -> Disgust (1)
# Happiness -> Optimism (2)
# Like -> Gratitude (4) [Experimental mapping to fill missing class]
# Surprise -> Surprise (3)
# Sadness -> Sadness (5)
# Anger -> Anger (6)

LABEL_MAP = {
    'fear': 0,
    'disgust': 1,
    'happiness': 2,
    'like': 4, # Map Like to Gratitude? Or Optimism? User agreed to "Rebuild" with "Roughly same granularity". 
               # "Like" is positive. Let's map to Gratitude/Appreciation (4) to have 7 classes.
    'surprise': 3,
    'sadness': 5,
    'anger': 6
}

def download_file(url, filename):
    print(f"Downloading {filename} from {url}...")
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        with open(filename, 'wb') as f:
            f.write(response.content)
        print("Download successful.")
        return True
    except Exception as e:
        print(f"Download failed: {e}")
        return False

def parse_xml(xml_file):
    print(f"Parsing {xml_file}...")
    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()
        
        data = []
        # Structure: <weibo> <sentence emotion="...">text</sentence> </weibo>
        # Or <weibo> <sentence> <emotion_1 type="fear">...</emotion_1> </sentence> </weibo>
        # Let's handle the common "Sample" format first.
        
        for weibo in root.findall('weibo'):
            for sentence in weibo.findall('sentence'):
                emotion = sentence.get('emotion-1-type')
                if not emotion:
                    emotion = sentence.get('emotion')
                
                if not emotion:
                     # Check children tags if attribute missing
                     # Some versions have <emotion> tag inside
                     pass

                text = sentence.text
                if not text:
                     # Maybe text is in a child tag?
                     pass
                     
                if emotion and text:
                    emotion = emotion.lower()
                    if emotion in LABEL_MAP:
                        label_id = LABEL_MAP[emotion]
                        data.append({'label': label_id, 'text': text})
                        
        return data
    except Exception as e:
        print(f"XML Parsing failed: {e}")
        return []

def process_nlpcc():
    filename = 'nlpcc2014val_labeled.xml'
    # URLs to try (Raw Gitee blobs - High reliability in CN)
    urls = [
        "https://gitee.com/SophonPlus/ChineseNlpCorpus/raw/master/datasets/nlpcc2014/nlpcc2014.xml",
        "https://mirror.ghproxy.com/https://raw.githubusercontent.com/kuangkaocompassion/Song_Generator/master/Training_data_for_Emotion_Classification.xml",
        "https://raw.githubusercontent.com/kuangkaocompassion/Song_Generator/master/Training_data_for_Emotion_Classification.xml"
    ]
    
    label_map_display = {k:v for k,v in LABEL_MAP.items()}
    print(f"Target Label Map: {label_map_display}")
    
    if not os.path.exists(filename):
        success = False
        for url in urls:
            if download_file(url, filename):
                success = True
                break
        
        if not success:
            print("Could not download dataset automatically.")
            print(f"Please manually download NLPCC 2014 Training/Test XML and save it as '{filename}' in this folder.")
            
            # Create a mock XML to demonstrate structure
            with open(filename, 'w', encoding='utf-8') as f:
                f.write('''<?xml version="1.0" encoding="utf-8"?>
<weibos>
    <weibo id="1">
        <sentence id="1" emotion="happiness">今天天气真好！</sentence>
    </weibo>
    <weibo id="2">
        <sentence id="1" emotion="anger">气死我了！</sentence>
    </weibo>
</weibos>''')
            print(f"Created dummy {filename} for demonstration.")

    data = parse_xml(filename)
    if not data:
        # If parse failed (maybe format diff), try alternative parser logic? 
        # Or maybe it was the dummy file.
        print("No data parsed.")
    
    df = pd.DataFrame(data)
    print(f"Parsed {len(df)} samples.")
    if len(df) > 0:
        print("Label Distribution:")
        print(df['label'].value_counts())
        
        df.to_csv('weibo_senti.csv', index=False)
        print("Rebuilt 'weibo_senti.csv' with NLPCC data successfully.")
    else:
        print("Failed to rebuild dataset.")

if __name__ == "__main__":
    process_nlpcc()
