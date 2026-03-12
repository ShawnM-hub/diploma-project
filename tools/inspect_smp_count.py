import json
import collections
import os

def inspect():
    smp_file = r'评测数据集\train\usual_train.txt'
    if not os.path.exists(smp_file):
        print("File not found")
        return

    data = []
    try:
        with open(smp_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except:
        pass
        
    if not data:
        print("Failed to load JSON")
        return

    print(f"Total raw samples: {len(data)}")
    
    counts = collections.Counter()
    for item in data:
        counts[item.get('label')] += 1
        
    print("Label Counts:")
    for l, c in counts.items():
        print(f"{l}: {c}")

if __name__ == "__main__":
    inspect()
