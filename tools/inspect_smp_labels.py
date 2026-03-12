from datasets import load_dataset
import datasets
datasets.logging.set_verbosity_error()

def inspect():
    ds = load_dataset('Um1neko/smp2020', split='train')
    print("Features:", ds.features)
    # print("Unique Labels:", set(ds['label'])) # Might fail if label col is different
    
    print("First item:", ds[0])
    
    # Try to guess columns
    text_col = 'text'
    if 'text' not in ds.column_names:
        text_col = [c for c in ds.column_names if c != 'label'][0]
        
    label_col = 'label'
    
    print(f"Using text col: {text_col}, label col: {label_col}")
    
    # Print sample for each label
    from collections import defaultdict
    samples = defaultdict(list)
    for item in ds:
        label = item[label_col]
        text = item[text_col]
        if len(samples[label]) < 3:
            samples[label].append(text)
            
        if all(len(v) >= 3 for v in samples.values()) and len(samples) >= 6:
            break
            
    for label in sorted(samples.keys()):
        print(f"--- Label {label} ---")
        for t in samples[label]:
            print(t[:40])

if __name__ == "__main__":
    inspect()
