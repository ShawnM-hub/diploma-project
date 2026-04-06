import torch
from transformers import BertTokenizer
import torch.nn.functional as F
from .model import SentimentClassifier
from .config import Config
import os

class SentimentAnalyzer:
    def __init__(self):
        self.device = Config.DEVICE
        
        # Determine if we should use local files only
        use_local = os.path.isdir(Config.MODEL_NAME)
        
        print(f"[*] Initializing Tokenizer from: {Config.MODEL_NAME} (Local: {use_local})")
        self.tokenizer = BertTokenizer.from_pretrained(Config.MODEL_NAME, local_files_only=use_local)
        
        print(f"[*] Initializing Base Model from: {Config.MODEL_NAME} (Local: {use_local})")
        self.model = SentimentClassifier(Config.NUM_CLASSES, Config.MODEL_NAME, local_files_only=use_local)
        
        model_path = os.path.join(Config.MODEL_SAVE_PATH, Config.BEST_MODEL_NAME)
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model.eval()
            self.model.to(self.device)
            print(f"Loaded model from {model_path}")
        else:
            print(f"No model found at {model_path}, using random weights")
            self.model.eval()
            self.model.to(self.device)

    def predict(self, text):
        encoded_text = self.tokenizer.encode_plus(
            text,
            max_length=Config.MAX_LEN,
            add_special_tokens=True,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )
        
        input_ids = encoded_text['input_ids'].to(self.device)
        attention_mask = encoded_text['attention_mask'].to(self.device)
        
        with torch.no_grad():
            output, features = self.model(input_ids, attention_mask)
            probs = F.softmax(output, dim=1)
        
        probs = probs.flatten().cpu().numpy()
        features = features.flatten().cpu().numpy()
        
        class_idx = probs.argmax()
        
        return {
            'class': int(class_idx),
            'probs': probs,
            'features': features
        }
