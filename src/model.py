import torch
import torch.nn as nn
from transformers import AutoModel

class MultiTaskBERT(nn.Module):
    def __init__(self, model_name="distilbert-base-uncased"):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        
        # Sentiment Head (2 classes)
        self.sentiment_head = nn.Linear(768, 2)
        # NER Head (9 classes for CoNLL)
        self.ner_head = nn.Linear(768, 9)
        # QA Head (Start/End logits)
        self.qa_head = nn.Linear(768, 2)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = outputs.last_hidden_state
        pooled_output = sequence_output[:, 0]  # CLS token
        
        return (
            self.sentiment_head(pooled_output),
            self.ner_head(sequence_output),
            self.qa_head(sequence_output)
        )