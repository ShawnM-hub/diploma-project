import torch
import torch.nn as nn
from transformers import BertModel, BertPreTrainedModel
from .config import Config

class SentimentClassifier(nn.Module):
    def __init__(self, n_classes, model_name, local_files_only=False):
        super(SentimentClassifier, self).__init__()
        self.bert = BertModel.from_pretrained(model_name, local_files_only=local_files_only)
        # Multi-Sample Dropout: 5 dropout layers with same keep probability
        self.dropouts = nn.ModuleList([nn.Dropout(p=0.3) for _ in range(5)])
        self.out = nn.Linear(self.bert.config.hidden_size, n_classes)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        # pooled_output is the output of the CLS token passed through a dense layer + activation
        # we can also just take last_hidden_state[:, 0, :]
        pooled_output = outputs.pooler_output
        
        # Multi-Sample Dropout forward pass
        for i, dropout in enumerate(self.dropouts):
            if i == 0:
                logits = self.out(dropout(pooled_output))
            else:
                logits += self.out(dropout(pooled_output))
                
        logits = logits / len(self.dropouts)
        return logits, pooled_output
