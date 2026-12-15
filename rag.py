"""
RAG-модель на основе дообученной Qwen (или базовой, если дообучения не было).
1. Читает текстовые файлы из data/docs/
2. Создаёт эмбеддинги через sentence-transformers и индекс FAISS
3. При вопросе ищет релевантные фрагменты и отвечает с помощью Qwen
"""

import os
import glob
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
FINETUNED_DIR = "./qwen25-1b-exam-lora"  # если дообучали
USE_FINETUNED = os.path.isdir(FINETUNED_DIR)
DOCS_DIR = "data/docs"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 3


def load_documents(docs_dir):
    docs = []
    paths = sorted(glob.glob(os.path.join(docs_dir, "*.txt")))
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            content = f.read().strip()
        if content:
            docs.append({"source": os.path.basename(p), "text": content})
    return docs


def build_index(docs, embed_model):
    texts = [d["text"] for d in docs]
    embeddings = embed_model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index, embeddings


def search(index, docs, embed_model, query, top_k=TOP_K):
    q_emb = embed_model.encode([query], convert_to_numpy=True)
    distances, indices = index.search(q_emb, top_k)
    results = []
    for idx in indices[0]:
        if 0 <= idx < len(docs):
            results.append(docs[idx])
    return results


def main():
    print("Загружаю токенизатор и модель Qwen...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    model_path = FINETUNED_DIR if USE_FINETUNED else BASE_MODEL
    print(f"Использую модель: {model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype="auto",
        device_map="auto",
    )

    print("Загружаю модель эмбеддингов и документы...")
    embed_model = SentenceTransformer(EMBED_MODEL)
    docs = load_documents(DOCS_DIR)
    if not docs:
        print(f"Нет документов в {DOCS_DIR}. Положите туда .txt файлы и запустите снова.")
        return

    print(f"Строю векторный индекс по {len(docs)} документам...")
    index, _ = build_index(docs, embed_model)

    print("\nRAG готов! Пишите вопрос. Выход: exit / quit / выход\n")
    while True:
        try:
            query = input("Вы: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nВыход.")
            break
        if query.lower() in ("exit", "quit", "выход", "q"):
            print("Выход.")
            break
        if not query:
            continue

        # Поиск релевантных фрагментов
        found = search(index, docs, embed_model, query)
        context = "\n\n".join([f"[{d['source']}] {d['text']}" for d in found])

        prompt = (
            f"Ответь на вопрос, основываясь только на приведённом контексте.\n"
            f"Контекст:\n{context}\n\n"
            f"Вопрос: {query}\n"
            f"Ответ:"
        )

        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer([text], return_tensors="pt").to(model.device)

        generated_ids = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.5,
            top_p=0.9,
            do_sample=True,
        )
        generated_ids = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
        ]
        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

        print(f"\nИИ: {response}")
        print(f"(использовано источников: {', '.join(d['source'] for d in found)})\n")


if __name__ == "__main__":
    main()
