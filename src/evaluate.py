import torch
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import numpy as np
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import Config
from src.dataset import load_data, create_data_loader
from src.model import SentimentClassifier
from tqdm import tqdm

def evaluate():
    # 1. Setup Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 2. Load Data
    print("Loading test data...")
    # We only need test data for final evaluation
    _, _, test_data, tokenizer = load_data()
    
    if hasattr(test_data, 'empty'):
        is_empty = test_data.empty
    else:
        is_empty = not test_data

    if is_empty:
        print("Error: No test data found.")
        return

    test_loader = create_data_loader(test_data, tokenizer, Config.MAX_LEN, Config.BATCH_SIZE)
    print(f"Test Set Size: {len(test_data)}")

    # 3. Load Model
    print("Loading model...")
    model = SentimentClassifier(Config.NUM_CLASSES, Config.MODEL_NAME)
    
    import os
    model_path = os.path.join(Config.MODEL_SAVE_PATH, Config.BEST_MODEL_NAME)
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("Model weights loaded successfully.")
    except FileNotFoundError:
        print(f"Error: Model file not found at {Config.MODEL_SAVE_PATH}. Please train the model first.")
        return
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    model = model.to(device)
    model.eval()

    # 4. Inference
    y_pred = []
    y_true = []

    print("Running evaluation...")
    with torch.no_grad():
        for d in tqdm(test_loader, desc="Evaluating"):
            input_ids = d["input_ids"].to(device)
            attention_mask = d["attention_mask"].to(device)
            targets = d["labels"].to(device)

            logits, _ = model(input_ids, attention_mask=attention_mask)
            # logits = outputs # model returns raw logits, not HF object
            probs = torch.softmax(logits, dim=1) # Get probabilities

            # Standard Argmax Prediction
            y_pred.extend(torch.argmax(probs, dim=1).cpu().numpy())
            y_true.extend(targets.cpu().numpy())

    # 5. Metrics
    print("\n" + "="*50)
    print("Evaluation Results")
    print("="*50)
    
    # Label Names (Dynamic from Config)
    # 0:Fear, 1:Disgust, 2:Happiness, 3:Surprise, 4:Sadness, 5:Anger
    target_names = [Config.ID2LABEL[i] for i in range(Config.NUM_CLASSES)]
    
    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=target_names, labels=[i for i in range(Config.NUM_CLASSES)], digits=4))
    
    # Accuracy
    acc = accuracy_score(y_true, y_pred)
    print(f"Overall Accuracy: {acc:.4f}\n")

    # Confusion Matrix
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

if __name__ == "__main__":
    evaluate()
