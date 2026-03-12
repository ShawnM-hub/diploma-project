import sys
import os

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import load_data, create_data_loader
from src.config import Config

def verify_data_loading():
    print("Testing data loading...")
    try:
        train_df, val_df, test_df, tokenizer = load_data()
        print(f"Successfully loaded data.")
        print(f"Train samples: {len(train_df)}")
        print(f"Val samples: {len(val_df)}")
        print(f"Test samples: {len(test_df)}")
        
        # Test DataLoader creation
        loader = create_data_loader(train_df, tokenizer, Config.MAX_LEN, batch_size=2)
        batch = next(iter(loader))
        print("DataLoader works! Batch keys:", batch.keys())
        print("Input IDs shape:", batch['input_ids'].shape)
        
    except Exception as e:
        print(f"Verification failed: {e}")
        raise e

if __name__ == "__main__":
    verify_data_loading()
