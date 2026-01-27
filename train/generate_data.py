
import csv
import sys
import os
from pathlib import Path

# Add parent directory to path to import classify_data
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from classify_data import classify_intent, classify_emotion

def generate_labeled_data():
    input_path = Path("d:/data_label/kaggle/train_data.csv")
    output_path = Path("d:/data_label/labeled_train.csv")
    
    print(f"Reading from {input_path}...")
    
    labeled_data = []
    
    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            count = 0
            for row in reader:
                text = row.get('Review', '').strip()
                if not text:
                    continue
                    
                intent = classify_intent(text)
                emotion = classify_emotion(text)
                
                # Filter out 'khac' and 'trung_lap' if we want high quality data?
                # Actually, 'khac' (other) is a valid class (None).
                # 'trung_lap' (neutral) is valid.
                
                labeled_data.append({
                    'text': text,
                    'intent': intent,
                    'emotion': emotion
                })
                count += 1
                if count % 1000 == 0:
                    print(f"Processed {count} rows...")
                    
        print(f"Finished processing {len(labeled_data)} rows.")
        
        print(f"Writing to {output_path}...")
        with open(output_path, 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['text', 'intent', 'emotion'])
            writer.writeheader()
            writer.writerows(labeled_data)
            
        print("Done.")
        
    except FileNotFoundError:
        print(f"Error: Could not find {input_path}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    generate_labeled_data()
