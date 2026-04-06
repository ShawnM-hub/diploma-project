import sys
import os

# Add project root to sys.path
sys.path.append(os.getcwd())

from src.inference import SentimentAnalyzer
from src.config import Config

print("--- Offline Initialization Test ---")
print(f"Config.MODEL_NAME: {Config.MODEL_NAME}")

try:
    analyzer = SentimentAnalyzer()
    print("[SUCCESS] SentimentAnalyzer initialized successfully!")
    
    test_text = "今天天气真不错，心情很好。"
    result = analyzer.predict(test_text)
    print(f"Test Prediction for '{test_text}':")
    print(f"  Class: {result['class']} ({Config.ID2LABEL[result['class']]})")
    
except Exception as e:
    print(f"[FAILURE] Initialization failed with error: {str(e)}")
    import traceback
    traceback.print_exc()
