import torch
import os

class Config:
    # Model Configuration
    _base_model_name = "hfl/chinese-roberta-wwm-ext"
    _local_model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'saved_models', 'chinese-roberta-wwm-ext')
    
    # Priority: Local path > Online name
    MODEL_NAME = _local_model_path if os.path.exists(_local_model_path) else _base_model_name
    NUM_CLASSES = 7
    MAX_LEN = 128
    
    # Path Configuration
    ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_PATH = os.path.join(ROOT_DIR, 'sentiment_data.csv')
    MODEL_SAVE_PATH = os.path.join(ROOT_DIR, 'saved_models')
    BEST_MODEL_NAME = 'best_model.pth'
    
    # Training Configuration
    SEED = 42
    BATCH_SIZE = 32
    EPOCHS = 5
    LEARNING_RATE = 2e-5
    PATIENCE = 3
    FOCAL_GAMMA = 2.0
    
    # Device
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Label Mapping
    # 0:Fear, 1:Disgust, 2:Happiness, 3:Surprise, 4:Sadness, 5:Anger
    ID2LABEL = {
        0: "Fear (恐惧)",
        1: "Disgust (厌恶)",
        2: "Happiness (喜悦)",
        3: "Surprise (惊讶)",
        4: "Sadness (悲伤)",
        5: "Anger (愤怒)",
        6: "Neutral (中性)"
    }
    LABEL2ID = {v: k for k, v in ID2LABEL.items()}
    
    @staticmethod
    def ensure_dirs():
        if not os.path.exists(Config.MODEL_SAVE_PATH):
            os.makedirs(Config.MODEL_SAVE_PATH)
