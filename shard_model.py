import os
from transformers import AutoModelForCausalLM, AutoTokenizer

src = r"G:\Гаврилюк\qwen_exam_ai\qwen25-1b-exam-lora"
old = os.path.join(src, "model.safetensors")

print("Загружаю модель в RAM...")
model = AutoModelForCausalLM.from_pretrained(src, torch_dtype="auto")
tokenizer = AutoTokenizer.from_pretrained(src)

print("Сохраняю частями по 1500 МБ...")
model.save_pretrained(src, max_shard_size="1500MB", safe_serialization=True)
tokenizer.save_pretrained(src)

shards = sorted(f for f in os.listdir(src)
                if f.startswith("model-") and f.endswith(".safetensors"))
if shards and os.path.exists(old):
    os.remove(old)
    print("Старый цельный model.safetensors удалён.")
print("Готово:")
for s in shards:
    print(" ", s)