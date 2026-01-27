import torch.nn as nn
from transformers import AutoModel

class JointPhoBERT(nn.Module):
    def __init__(self, model_name="vinai/phobert-base", num_intents=11, num_emotions=3):
        super(JointPhoBERT, self).__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.drop = nn.Dropout(p=0.3)
        self.intent_out = nn.Linear(self.bert.config.hidden_size, num_intents)
        self.emotion_out = nn.Linear(self.bert.config.hidden_size, num_emotions)
        
    def forward(self, input_ids, attention_mask):
        _, pooled_output = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=False
        )
        output = self.drop(pooled_output)
        intent_logits = self.intent_out(output)
        emotion_logits = self.emotion_out(output)
        
        return intent_logits, emotion_logits
