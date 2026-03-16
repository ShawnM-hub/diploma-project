import torch
from torch import nn
from torch.optim import AdamW
from transformers import BertTokenizer, get_linear_schedule_with_warmup
from collections import defaultdict
import numpy as np
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import Config
from src.dataset import create_data_loader, load_data
from src.model import SentimentClassifier
from src.utils import set_seed, compute_metrics, plot_history
from src.loss import FocalLoss

from tqdm import tqdm

def train_epoch(model, data_loader, loss_fn, optimizer, device, scheduler, n_examples):
    model = model.train()
    
    losses = []
    correct_predictions = 0
    all_preds = []
    all_labels = []
    
    for d in tqdm(data_loader, desc="Training Steps", unit="batch"):
        input_ids = d["input_ids"].to(device)
        attention_mask = d["attention_mask"].to(device)
        targets = d["labels"].to(device)
        
        # Get model outputs
        outputs, _ = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        _, preds = torch.max(outputs, dim=1)
        loss = loss_fn(outputs, targets)
        
        correct_predictions += torch.sum(preds == targets)
        losses.append(loss.item())
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(targets.cpu().numpy())
        
        loss.backward()
        
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        
    # Calculate metrics
    avg_loss = np.mean(losses)
    metrics = compute_metrics(all_preds, all_labels)
    
    return metrics['accuracy'], metrics['f1'], avg_loss

def eval_model(model, data_loader, loss_fn, device, n_examples):
    model = model.eval()
    
    losses = []
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for d in data_loader:
            input_ids = d["input_ids"].to(device)
            attention_mask = d["attention_mask"].to(device)
            targets = d["labels"].to(device)
            
            outputs, _ = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            _, preds = torch.max(outputs, dim=1)
            
            loss = loss_fn(outputs, targets)
            losses.append(loss.item())
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(targets.cpu().numpy())
            
    metrics = compute_metrics(all_preds, all_labels)
    from sklearn.metrics import f1_score
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
            
    return metrics['accuracy'], macro_f1, np.mean(losses) 
    
def train():
    set_seed(Config.SEED)
    
    print("Loaded Configuration:")
    print(f"Num Classes: {Config.NUM_CLASSES}")
    print(f"Label Mapping: {Config.ID2LABEL}")
    
    # Process Data
    train_df, val_df, test_df, tokenizer = load_data()
    
    print(f"Training Set Size: {len(train_df)}")
    print(f"Validation Set Size: {len(val_df)}")
    
    train_data_loader = create_data_loader(train_df, tokenizer, Config.MAX_LEN, Config.BATCH_SIZE)
    val_data_loader = create_data_loader(val_df, tokenizer, Config.MAX_LEN, Config.BATCH_SIZE)
    
    # Initialize Model
    device = Config.DEVICE
    model = SentimentClassifier(Config.NUM_CLASSES, Config.MODEL_NAME)
    model = model.to(device)
    
    # Optimization
    optimizer = AdamW(model.parameters(), lr=Config.LEARNING_RATE)
    total_steps = len(train_data_loader) * Config.EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps
    )

    # Use Focal Loss to handle class imbalance
    loss_fn = FocalLoss(gamma=Config.FOCAL_GAMMA).to(device)
    
    # Training Loop
    history = defaultdict(list)
    best_f1 = 0
    patience_counter = 0
    
    Config.ensure_dirs()
    
    print(f"Training on device: {device}")
    
    for epoch in range(Config.EPOCHS):
        print(f'Epoch {epoch + 1}/{Config.EPOCHS}')
        print('-' * 10)
        
        train_acc, train_f1, train_loss = train_epoch(
            model,
            train_data_loader,
            loss_fn,
            optimizer,
            device,
            scheduler,
            len(train_data_loader.dataset)
        )
        
        # Validation
        val_acc, val_f1, val_loss = eval_model(
            model,
            val_data_loader,
            loss_fn,
            device,
            len(val_df)
        )
        
        print(f'Train loss {train_loss:.4f} acc {train_acc:.4f} f1 {train_f1:.4f}')
        print(f'Val   loss {val_loss:.4f} acc {val_acc:.4f} f1 {val_f1:.4f} (Macro)')
        
        history['train_acc'].append(train_acc)
        history['train_loss'].append(train_loss)
        history['val_acc'].append(val_acc)
        history['val_loss'].append(val_loss)
        
        # Save best model based on validation F1
        if val_f1 > best_f1:
            torch.save(model.state_dict(), os.path.join(Config.MODEL_SAVE_PATH, Config.BEST_MODEL_NAME))
            best_f1 = val_f1
            patience_counter = 0
            print(f"Model saved with val_f1: {best_f1:.4f}")
        else:
            patience_counter += 1
            print(f"Validation F1 did not improve. Patience: {patience_counter}/{Config.PATIENCE}")
            if patience_counter >= Config.PATIENCE:
                print("Early stopping triggered.")
                break
            
    # Plot training history
    plot_path = os.path.join(Config.ROOT_DIR, 'training_history.png')
    # history needs to be converted to CPU/clean list if it contains tensors
    clean_history = {
        'train_acc': [x.cpu().item() if torch.is_tensor(x) else x for x in history['train_acc']],
        'train_loss': [x for x in history['train_loss']],
        'val_acc': [x.cpu().item() if torch.is_tensor(x) else x for x in history['val_acc']],
        'val_loss': [x for x in history['val_loss']]
    }
    plot_history(clean_history, plot_path)

            
if __name__ == "__main__":
    train()
