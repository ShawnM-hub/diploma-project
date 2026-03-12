import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from transformers import BertTokenizer
from .config import Config

from sklearn.model_selection import train_test_split

class SentimentDataset(Dataset):
    def __init__(self, data, tokenizer, max_len, n_samples=None):
        if isinstance(data, str):
            self.data = pd.read_csv(data)
        else:
            self.data = data
            
        # Clean data: remove rows with empty text
        self.data.dropna(subset=['text'], inplace=True)
        # Ensure labels are integers
        self.data['label'] = self.data['label'].astype(int)
        
        if n_samples and n_samples < len(self.data):
             # Strategy: Ensure every class is represented
             unique_labels = self.data['label'].unique()
             dfs = []
             
             # Step 1: Pick 1 sample from each class to guarantee coverage
             for label in unique_labels:
                 label_data = self.data[self.data['label'] == label]
                 if not label_data.empty:
                     dfs.append(label_data.sample(n=1, random_state=42))
             
             current_selection = pd.concat(dfs)
             
             # Step 2: Fill the rest randomly
             if len(current_selection) < n_samples:
                 remaining_count = n_samples - len(current_selection)
                 remaining_data = self.data.drop(current_selection.index)
                 if not remaining_data.empty:
                     extra_selection = remaining_data.sample(n=min(remaining_count, len(remaining_data)), random_state=42)
                     current_selection = pd.concat([current_selection, extra_selection])
             
             self.data = current_selection.sample(frac=1, random_state=42).reset_index(drop=True)
        
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.texts = self.data['text'].tolist()
        self.labels = self.data['label'].tolist()
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, item):
        text = str(self.texts[item])
        label = self.labels[item]
        
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )
        
        return {
            'text': text,
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def create_data_loader(data, tokenizer, max_len, batch_size, n_samples=None):
    ds = SentimentDataset(
        data=data,
        tokenizer=tokenizer,
        max_len=max_len,
        n_samples=n_samples
    )
    
    return DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=0, # Windows often has issues with mulitprocessing in dataloader
        shuffle=True
    )

def load_data():
    df = pd.read_csv(Config.DATA_PATH)
    
    # Simple split: 80% train, 10% val, 10% test with stratified sampling
    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=Config.SEED, stratify=df['label'])
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=Config.SEED, stratify=temp_df['label'])
    
    tokenizer = BertTokenizer.from_pretrained(Config.MODEL_NAME)
    
    return train_df, val_df, test_df, tokenizer
