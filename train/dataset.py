import torch
from torch.utils.data import Dataset
import pandas as pd
from transformers import AutoTokenizer

class PhoBERTDataset(Dataset):
    def __init__(self, data_path, tokenizer_name="vinai/phobert-base", max_len=128):
        self.data = pd.read_csv(data_path)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_len = max_len
        
        # Define mappings based on classify_data.py
        self.intent_labels = [
            "chao_hoi_chung", 
            "dat_ban", 
            "dat_mon_an", 
            "yeu_cau_mon_an", 
            "phan_hoi_tich_cuc", 
            "phan_hoi_tieu_cuc", 
            "thong_tin_quan", 
            "thong_tin_dich_vu", 
            "thong_tin_phuong_thuc_thanh_toan", 
            "thong_tin_mon_an",
            "khac"
        ]
        
        self.emotion_labels = [
            "tich_cuc",
            "tieu_cuc",
            "trung_lap"
        ]
        
        self.intent2id = {label: i for i, label in enumerate(self.intent_labels)}
        self.emotion2id = {label: i for i, label in enumerate(self.emotion_labels)}
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, index):
        row = self.data.iloc[index]
        text = str(row['text'])
        intent = row['intent']
        emotion = row['emotion']
        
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
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'intent_label': torch.tensor(self.intent2id.get(intent, self.intent2id["khac"]), dtype=torch.long),
            'emotion_label': torch.tensor(self.emotion2id.get(emotion, self.emotion2id["trung_lap"]), dtype=torch.long)
        }
