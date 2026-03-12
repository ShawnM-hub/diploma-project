from datasets import load_dataset

def inspect():
    try:
        ds = load_dataset("Johnson8187/Chinese_Multi-Emotion_Dialogue_Dataset")
        print("Dataset Keys:", ds.keys())
        for split in ds.keys():
            if len(ds[split]) > 0:
                print(f"Sample from {split}: {ds[split][0]}")
                break
    except Exception as e:
        print(e)

if __name__ == "__main__":
    inspect()
