import os, json
from datasets import load_dataset

def save_to_json(data, filename):
    os.makedirs("data/processed", exist_ok=True)
    with open(f"data/processed/{filename}", "w") as f:
        json.dump(data, f)

def run_preprocessing():
    print("🚀 Starting data preprocessing...")
    
    # 1. Sentiment (SST2)
    print("Downloading SST2...")
    sst2 = load_dataset("glue", "sst2", split="train[:1000]")
    save_to_json([{"text": x["sentence"], "label": x["label"]} for x in sst2], "sentiment_train.json")
    
    # 2. NER (CoNLL2003) - UPDATED TO SCRIPTLESS VERSION
    print("Downloading CoNLL2003 (Scriptless Version)...")
    # 'lhoestq/conll2003' is a clean version without the restricted .py builder script
    conll = load_dataset("lhoestq/conll2003", split="train[:1000]")
    save_to_json([{"tokens": x["tokens"], "tags": x["ner_tags"]} for x in conll], "ner_train.json")
    
    # 3. QA (SQuAD)
    print("Downloading SQuAD...")
    squad = load_dataset("squad", split="train[:1000]")
    save_to_json([{"context": x["context"], "question": x["question"], "answers": x["answers"]} for x in squad], "qa_train.json")
    
    print("✅ Preprocessing complete! Files saved in data/processed/")

if __name__ == "__main__":
    run_preprocessing()