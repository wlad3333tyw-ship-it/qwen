"""
Дообучение Qwen 2.5-1.5B-Instruct на своих файлах.
Работает на CPU и на CUDA (RTX 4060).
Без библиотеки peft/trl — избегаем конфликтов версий.
"""

import json
import os
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DATA_FILE = "data/exam_sample.jsonl"
OUTPUT_DIR = "./qwen25-1b-exam-lora"


class TextDataset(Dataset):
    def __init__(self, records, tokenizer, max_length=512):
        self.examples = []
        for rec in records:
            text = (
                "system\nВы — полезный ассистент для демо-экзамена.\n"
                f"user\n{rec['instruction']}\n"
                f"assistant\n{rec['response']}\n"
            )
            enc = tokenizer(text, truncation=True, max_length=max_length, return_tensors="pt")
            self.examples.append({
                "input_ids": enc["input_ids"][0],
                "attention_mask": enc["attention_mask"][0],
                "labels": enc["input_ids"][0].clone(),
            })

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


def load_records(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            # Поддерживаем оба формата: instruction/response или question/answer
            instruction = rec.get("instruction") or rec.get("question")
            response = rec.get("response") or rec.get("answer")
            if instruction and response:
                records.append({"instruction": instruction, "response": response})
    return records


def main():
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    print(f"Устройство: {device}")

    print("Загружаю модель и токенизатор...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if use_cuda:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            device_map="auto",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True,
            torch_dtype="auto",
        )
        model = model.to(device)

    print(f"Загружаю данные из {DATA_FILE}...")
    records = load_records(DATA_FILE)
    dataset = TextDataset(records, tokenizer)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    num_epochs = 3
    accumulation_steps = 4

    model.train()
    for epoch in range(num_epochs):
        total_loss = 0
        optimizer.zero_grad()
        for i, batch in enumerate(dataloader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss / accumulation_steps
            loss.backward()

            total_loss += loss.item()

            if (i + 1) % accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()

        avg_loss = total_loss / len(dataloader)
        print(f"Эпоха {epoch + 1}/{num_epochs}, средний loss: {avg_loss:.4f}")

    print(f"Сохраняю модель в {OUTPUT_DIR}...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Готово! Модель сохранена.")


if __name__ == "__main__":
    main()
