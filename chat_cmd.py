"""
Запуск Qwen 2.5-1.5B-Instruct в командной строке (CMD).
Работает на CPU (медленно) или на GPU, если есть.
Первый запуск скачает модель (~3 ГБ) с Hugging Face — нужен интернет.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"


def load_model():
    print(f"Загружаю модель {MODEL_NAME} ... (подождите, это может занять время)")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        torch_dtype="auto",
        device_map="auto",  # автоматически CPU или GPU
    )
    return tokenizer, model


def chat(tokenizer, model):
    print("\nГотово! Пишите свои вопросы. Для выхода введите: exit / quit / выход\n")
    while True:
        try:
            user_input = input("Вы: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nВыход.")
            break

        if user_input.lower() in ("exit", "quit", "выход", "q"):
            print("Выход.")
            break
        if not user_input:
            continue

        messages = [{"role": "user", "content": user_input}]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer([text], return_tensors="pt").to(model.device)

        generated_ids = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
        )
        # обрезаем входные токены, оставляем только ответ
        generated_ids = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
        ]
        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        print(f"ИИ: {response}")


if __name__ == "__main__":
    tokenizer, model = load_model()
    chat(tokenizer, model)
