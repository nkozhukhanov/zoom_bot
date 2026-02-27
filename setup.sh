#!/usr/bin/env bash
set -e

echo ""
echo "=== Zoom Meeting Summarizer — установка ==="
echo ""

# 1. Homebrew
if ! command -v brew &>/dev/null; then
    echo "Homebrew не найден. Устанавливаю..."
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
else
    echo "[OK] Homebrew установлен."
fi

# 2. Python 3
if ! command -v python3 &>/dev/null; then
    echo "Python3 не найден. Устанавливаю через brew..."
    brew install python
else
    echo "[OK] Python3 найден: $(python3 --version)"
fi

# 3. ffmpeg
if ! command -v ffmpeg &>/dev/null; then
    echo "ffmpeg не найден. Устанавливаю..."
    brew install ffmpeg
else
    echo "[OK] ffmpeg установлен."
fi

# 4. whisper-cpp
if ! command -v whisper-cli &>/dev/null; then
    echo "whisper-cli не найден. Устанавливаю whisper-cpp..."
    brew install whisper-cpp
else
    echo "[OK] whisper-cli установлен."
fi

# 5. Python-зависимости
echo ""
echo "Устанавливаю Python-зависимости..."
pip3 install -r requirements.txt

# 6. Модель whisper medium
MODEL_DIR="./models"
MODEL_FILE="$MODEL_DIR/ggml-medium.bin"
if [ -f "$MODEL_FILE" ]; then
    echo "[OK] Модель whisper medium найдена."
else
    echo "Скачиваю модель whisper medium (~1.5 GB)..."
    mkdir -p "$MODEL_DIR"
    curl -L -o "$MODEL_FILE" "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-medium.bin"
    echo "[OK] Модель скачана."
fi

# 7. Создание .env
if [ -f ".env" ]; then
    echo "[OK] Файл .env уже существует."
else
    cp .env.example .env
    echo ""
    echo "Создан файл .env из шаблона."
    echo ""
    echo ">>> ВАЖНО: заполните .env реальными значениями <<<"
    echo ""

    read -rp "Введите ваш OPENAI_API_KEY (или Enter, чтобы пропустить): " user_openai_key
    if [ -n "$user_openai_key" ]; then
        if [[ "$OSTYPE" == "darwin"* ]]; then
            sed -i '' "s|^OPENAI_API_KEY=.*|OPENAI_API_KEY=$user_openai_key|" .env
        else
            sed -i "s|^OPENAI_API_KEY=.*|OPENAI_API_KEY=$user_openai_key|" .env
        fi
    fi

    read -rp "Введите TELEGRAM_BOT_TOKEN (или Enter, чтобы пропустить): " user_tg_token
    if [ -n "$user_tg_token" ]; then
        if [[ "$OSTYPE" == "darwin"* ]]; then
            sed -i '' "s|^TELEGRAM_BOT_TOKEN=.*|TELEGRAM_BOT_TOKEN=$user_tg_token|" .env
        else
            sed -i "s|^TELEGRAM_BOT_TOKEN=.*|TELEGRAM_BOT_TOKEN=$user_tg_token|" .env
        fi
    fi

    read -rp "Введите TELEGRAM_CHAT_ID (или Enter, чтобы пропустить): " user_tg_chat
    if [ -n "$user_tg_chat" ]; then
        if [[ "$OSTYPE" == "darwin"* ]]; then
            sed -i '' "s|^TELEGRAM_CHAT_ID=.*|TELEGRAM_CHAT_ID=$user_tg_chat|" .env
        else
            sed -i "s|^TELEGRAM_CHAT_ID=.*|TELEGRAM_CHAT_ID=$user_tg_chat|" .env
        fi
    fi
fi

echo ""
echo "=== Установка завершена ==="
echo ""
echo "Для запуска:"
echo "  python3 main.py"
echo ""
