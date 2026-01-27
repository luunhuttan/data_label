
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from transformers import get_linear_schedule_with_warmup
from torch.optim import AdamW
import numpy as np
from tqdm import tqdm
import os

from dataset import PhoBERTDataset
from model import JointPhoBERT

def train_epoch(model, data_loader, loss_fn, optimizer, device, scheduler, n_examples):
    model = model.train()
    
    losses = []
    correct_predictions_intent = 0
    correct_predictions_emotion = 0
    
    for d in tqdm(data_loader, desc="Training"):
        input_ids = d["input_ids"].to(device)
        attention_mask = d["attention_mask"].to(device)
        intent_labels = d["intent_label"].to(device)
        emotion_labels = d["emotion_label"].to(device)
        
        intent_logits, emotion_logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        _, preds_intent = torch.max(intent_logits, dim=1)
        _, preds_emotion = torch.max(emotion_logits, dim=1)
        
        loss_intent = loss_fn(intent_logits, intent_labels)
        loss_emotion = loss_fn(emotion_logits, emotion_labels)
        loss = loss_intent + loss_emotion
        
        correct_predictions_intent += torch.sum(preds_intent == intent_labels)
        correct_predictions_emotion += torch.sum(preds_emotion == emotion_labels)
        
        losses.append(loss.item())
        
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        
    return correct_predictions_intent.double() / n_examples, correct_predictions_emotion.double() / n_examples, np.mean(losses)

def eval_model(model, data_loader, loss_fn, device, n_examples):
    model = model.eval()
    
    losses = []
    correct_predictions_intent = 0
    correct_predictions_emotion = 0
    
    with torch.no_grad():
        for d in tqdm(data_loader, desc="Validation"):
            input_ids = d["input_ids"].to(device)
            attention_mask = d["attention_mask"].to(device)
            intent_labels = d["intent_label"].to(device)
            emotion_labels = d["emotion_label"].to(device)
            
            intent_logits, emotion_logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            
            _, preds_intent = torch.max(intent_logits, dim=1)
            _, preds_emotion = torch.max(emotion_logits, dim=1)
            
            loss_intent = loss_fn(intent_logits, intent_labels)
            loss_emotion = loss_fn(emotion_logits, emotion_labels)
            loss = loss_intent + loss_emotion
            
            correct_predictions_intent += torch.sum(preds_intent == intent_labels)
            correct_predictions_emotion += torch.sum(preds_emotion == emotion_labels)
            
            losses.append(loss.item())
            
    return correct_predictions_intent.double() / n_examples, correct_predictions_emotion.double() / n_examples, np.mean(losses)

def main():
    # Config
    BATCH_SIZE = 16
    MAX_LEN = 128
    EPOCHS = 3
    DATA_PATH = "d:/data_label/labeled_train.csv"
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {DEVICE}")
    
    # Data
    dataset = PhoBERTDataset(DATA_PATH, max_len=MAX_LEN)
    # DEBUG: Limit data for verification
    dataset.data = dataset.data.iloc[:50]
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_data_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_data_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    
    # Model
    model = JointPhoBERT(num_intents=len(dataset.intent_labels), num_emotions=len(dataset.emotion_labels))
    model = model.to(DEVICE)
    
    # Optimizer
    optimizer = AdamW(model.parameters(), lr=2e-5)
    total_steps = len(train_data_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0,
        num_training_steps=total_steps
    )
    loss_fn = nn.CrossEntropyLoss().to(DEVICE)
    
    # Training Loop
    history = {'train_loss': [], 'val_loss': [], 'train_acc_intent': [], 'val_acc_intent': []}
    best_accuracy = 0
    
    for epoch in range(EPOCHS):
        print(f'Epoch {epoch + 1}/{EPOCHS}')
        print('-' * 10)
        
        train_acc_intent, train_acc_emotion, train_loss = train_epoch(
            model,
            train_data_loader,
            loss_fn,
            optimizer,
            DEVICE,
            scheduler,
            len(train_dataset)
        )
        
        print(f'Train loss {train_loss} | Intent Acc {train_acc_intent} | Emotion Acc {train_acc_emotion}')
        
        val_acc_intent, val_acc_emotion, val_loss = eval_model(
            model,
            val_data_loader,
            loss_fn,
            DEVICE,
            len(val_dataset)
        )
        
        print(f'Val   loss {val_loss} | Intent Acc {val_acc_intent} | Emotion Acc {val_acc_emotion}')
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc_intent'].append(train_acc_intent)
        history['val_acc_intent'].append(val_acc_intent)
        
        # Save best model based on Intent Accuracy (or average of both)
        avg_acc = (val_acc_intent + val_acc_emotion) / 2
        if avg_acc > best_accuracy:
            torch.save(model.state_dict(), 'd:/data_label/best_model_state.bin')
            best_accuracy = avg_acc
            print("Saved best model state")
            
    # Save final model
    torch.save(model.state_dict(), 'd:/data_label/final_model_state.bin')

if __name__ == "__main__":
    main()
