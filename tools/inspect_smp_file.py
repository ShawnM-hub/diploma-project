from datasets import load_dataset
import datasets
datasets.logging.set_verbosity_error()

def inspect():
    ds = load_dataset('Um1neko/smp2020', split='train')
    
    text_col = 'content' # I saw this in previous truncated output
    label_col = 'label'
    
    from collections import defaultdict
    samples = defaultdict(list)
    for item in ds:
        label = item[label_col]
        text = item[text_col]
        if len(samples[label]) < 3:
            samples[label].append(text)
            
        if all(len(v) >= 3 for v in samples.values()) and len(samples) >= 6:
            break
            
    with open('smp_sample.txt', 'w', encoding='utf-8') as f:
        for label in sorted(samples.keys()):
            f.write(f"--- Label {label} ---\n")
            for t in samples[label]:
                f.write(t[:50] + "\n")

if __name__ == "__main__":
    inspect()
