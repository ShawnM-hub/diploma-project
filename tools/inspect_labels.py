from datasets import load_dataset

def unique_labels():
    try:
        ds = load_dataset("Johnson8187/Chinese_Multi-Emotion_Dialogue_Dataset")
        # Assuming train split exists
        if 'train' in ds:
            unique = set(ds['train']['emotion'])
            print("Unique Labels:", unique)
        else:
            print("No train split found.")
    except Exception as e:
        print(e)
if __name__ == "__main__":
    unique_labels()
