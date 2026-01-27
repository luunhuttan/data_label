
import torch
from transformers import AutoTokenizer
import sys
import os

# Add parent directory to path to import train modules if needed (but train/model.py is in subfolder)
sys.path.append(os.path.join(os.path.dirname(__file__), "train"))

from model import JointPhoBERT
# We need intent/emotion labels. They are in dataset.py or classify_data.py
# Let's hardcode them for simplicity as they are in classify_data.py logic or dataset.py

INTENT_LABELS = [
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

EMOTION_LABELS = [
    "tich_cuc",
    "tieu_cuc",
    "trung_lap"
]

def predict(text, model, tokenizer, device, max_len=128):
    encoding = tokenizer.encode_plus(
        text,
        add_special_tokens=True,
        max_length=max_len,
        return_token_type_ids=False,
        padding='max_length',
        truncation=True,
        return_attention_mask=True,
        return_tensors='pt',
    )
    
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)
    
    with torch.no_grad():
        intent_logits, emotion_logits = model(input_ids, attention_mask)
        
    _, intent_pred = torch.max(intent_logits, dim=1)
    _, emotion_pred = torch.max(emotion_logits, dim=1)
    
    intent = INTENT_LABELS[intent_pred.item()]
    emotion = EMOTION_LABELS[emotion_pred.item()]
    
    return intent, emotion

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = JointPhoBERT(num_intents=len(INTENT_LABELS), num_emotions=len(EMOTION_LABELS))
    
    # Load weights
    model_path = "d:/data_label/best_model_state.bin"
    if not os.path.exists(model_path):
        print(f"Model file not found: {model_path}")
        return
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    
    tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base")
    
    test_cases = [
        "Mua về để được lâu ko?",
        "cho mình thêm nhiều ớt",
        "shop oi mon nay bao nhieu dz?",
        "quán có chỗ đậu xe không",
        "đồ ăn dở vãi"
    ]
    
    print(f"{'Text':<40} | {'Intent':<35} | {'Emotion'}")
    print("-" * 90)
    
    for text in test_cases:
        intent, emotion = predict(text, model, tokenizer, device)
        print(f"{text:<40} | {intent:<35} | {emotion}")

if __name__ == "__main__":
    main()
