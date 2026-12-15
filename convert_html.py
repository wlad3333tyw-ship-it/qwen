"""
Извлекает текст из ai_rag_tehnikum.html и готовит данные для проекта:
- data/docs/*.txt — для RAG (поиск по документам)
- data/exam_sample.jsonl — для дообучения (пары вопрос->ответ)
Безопасно для запуска repeatedly: не дублирует JSONL.
"""

import os
import re
import json
from html import unescape

HTML_FILE = r"C:\Users\vlad_\Desktop\ai_rag_tehnikum.html"
DOCS_DIR = "data/docs"
JSONL_FILE = "data/exam_sample.jsonl"


def strip_html(raw_html: str) -> str:
    """Удаляет HTML-теги, стили, скрипты и очищает пробелы."""
    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw_html)
    text = re.sub(r"<[^>]+>", " ", text)
    text = unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def split_into_sections(raw_html: str):
    """Разбивает HTML на секции по блокам slide."""
    pattern = r"(?is)<div class=\"slide\" id=\"([^\"]+)\">(.*?)(?=<div class=\"slide\" id=\"|<div class=\"final-summary\"|</body>)"
    matches = re.findall(pattern, raw_html)
    sections = []
    for slide_id, content in matches:
        clean = strip_html(content)
        if clean:
            sections.append((slide_id, clean))

    final_pattern = r"(?is)<div class=\"final-summary\">(.*?)</div>"
    final_match = re.search(final_pattern, raw_html)
    if final_match:
        clean = strip_html(final_match.group(1))
        if clean:
            sections.append(("final-summary", clean))

    return sections


def generate_qa_pairs(sections):
    """Генерирует пары вопрос->ответ из извлечённых секций."""
    qa_pairs = []

    topic_questions = {
        "what": [
            ("Что такое Ollama?", "Ollama - бесплатная программа для запуска ИИ-моделей локально на своём компьютере без сервера, видеокарты и интернета после установки."),
            ("Зачем нужен Ollama?", "Чтобы запускать языковые модели (Qwen, Llama, Mistral) прямо на своём ПК и получать ответы без интернета."),
        ],
        "install": [
            ("Как установить Ollama на Windows?", "Скачай OllamaSetup.exe с ollama.com, запусти установку, затем в командной строке выполни 'ollama --version' для проверки."),
            ("Как запустить Ollama-сервер?", "Выполни в командной строке 'ollama serve'. Должно появиться 'Listening on 127.0.0.1:11434'. Не закрывай окно."),
        ],
        "model": [
            ("Какая модель выбрана для демо-экзамена?", "Qwen2.5:1.5b - она занимает ~1 ГБ, требует 2-3 ГБ ОЗУ, отлично понимает русский и влезет в ПК с 4 ГБ ОЗУ."),
            ("Как скачать модель Qwen2.5:1.5b?", "Выполни команду 'ollama pull qwen2.5:1.5b'. Скачается около 1 ГБ."),
            ("Как проверить установленную модель?", "Выполни 'ollama list' - в списке должна быть модель qwen2.5:1.5b."),
        ],
        "rag": [
            ("Что такое RAG?", "RAG (Retrieval-Augmented Generation) - архитектура, где перед ответом языковая модель ищет релевантные фрагменты в базе знаний и использует их как контекст."),
            ("Чем отличается RAG от fine-tuning?", "Fine-tuning меняет веса модели (дорого, нужно переобучать для обновления знаний). RAG не меняет модель - просто ищет нужные фрагменты в базе документов и добавляет их в запрос."),
            ("Как работает ChromaDB?", "ChromaDB - локальная векторная база данных. Она хранит эмбеддинги текстов и позволяет быстро находить ближайшие по смыслу фрагменты к вопросу."),
        ],
        "use": [
            ("Как пользоваться ИИ-помощником на экзамене?", "Открой браузер, зайди на http://localhost:8080, задай вопрос по билетам и получи ответ со ссылкой на источник."),
            ("Что делать, если Ollama не найдена?", "Перезагрузи компьютер после установки и проверь переменную PATH."),
        ],
        "offline": [
            ("Нужен ли интернет для работы ИИ-помощника?", "Нет, после установки Ollama и скачивания модели всё работает локально без интернета. Интернет нужен только один раз."),
        ],
        "final-summary": [
            ("Из чего состоит локальная ИИ-система для демо-экзамена?", "Ollama для запуска моделей, Qwen2.5:1.5b как языковая модель, Flask-веб-интерфейс на http://localhost:8080 и RAG через ChromaDB с базой знаний из билетов."),
        ],
    }

    for section_id, text in sections:
        if section_id in topic_questions:
            for qa in topic_questions[section_id]:
                if isinstance(qa, tuple):
                    qa_pairs.append({"instruction": qa[0], "response": qa[1]})
                else:
                    qa_pairs.append(qa)

    section_titles = {
        "what": "О Ollama",
        "install": "Установка Ollama",
        "model": "Модель Qwen2.5:1.5b",
        "webui": "Веб-интерфейс",
        "texts": "Тексты для RAG из билетов",
        "rag": "Подключаем RAG",
        "use": "Как работать на экзамене",
        "offline": "Работа без интернета",
    }
    for section_id, text in sections:
        title = section_titles.get(section_id, section_id)
        short = " ".join(text.split())[:300]
        qa_pairs.append({
            "instruction": f"Расскажи о разделе '{title}' из руководства по демо-экзамену.",
            "response": short,
        })

    return qa_pairs


def load_existing_instructions(path):
    """Возвращает множество уже существующих instruction в JSONL."""
    existing = set()
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    existing.add(obj.get("instruction", ""))
                except json.JSONDecodeError:
                    continue
    return existing


def main():
    if not os.path.exists(HTML_FILE):
        print("Файл не найден: " + HTML_FILE)
        return

    os.makedirs(DOCS_DIR, exist_ok=True)

    with open(HTML_FILE, "r", encoding="utf-8") as f:
        raw_html = f.read()

    print("Извлекаю текст из HTML...")
    sections = split_into_sections(raw_html)

    for slide_id, text in sections:
        fname = slide_id + ".txt"
        fpath = os.path.join(DOCS_DIR, fname)
        with open(fpath, "w", encoding="utf-8") as f:
            f.write(text)
        print("  Сохранён: " + fpath + " (" + str(len(text)) + " символов)")

    qa_pairs = generate_qa_pairs(sections)

    existing = load_existing_instructions(JSONL_FILE)

    new_count = 0
    with open(JSONL_FILE, "a", encoding="utf-8") as f:
        for qa in qa_pairs:
            if qa["instruction"] not in existing:
                f.write(json.dumps(qa, ensure_ascii=False) + "\n")
                existing.add(qa["instruction"])
                new_count += 1

    total_lines = 0
    if os.path.exists(JSONL_FILE):
        with open(JSONL_FILE, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    total_lines += 1

    print("\nДобавлено " + str(new_count) + " пар вопрос-ответ в " + JSONL_FILE)
    print("Всего строк в JSONL: " + str(total_lines))
    print("\nГотово! Теперь можно запустить:")
    print("  python rag.py      - RAG на основе извлечённого текста")
    print("  python finetune.py - дообучение на новых данных")


if __name__ == "__main__":
    main()