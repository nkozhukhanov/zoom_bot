# Задача для Cursor — Локальная транскрипция Whisper (whisper.cpp через `whisper-cli`) + модель Medium

Этот файл — “постоянная инструкция” для Cursor: внедрить **локальную транскрипцию без сети** через **Homebrew `whisper-cpp`** + **ffmpeg** (нормализация в WAV), с дефолтной моделью **medium**.

## Как использовать
В чате Cursor напиши:

> Прочитай `docs/cursor_task_local_whispercpp_medium_ru.md` и реализуй всё по инструкции.

Потом запускай `python3 main.py` и тестируй.

---

## Предпосылки по окружению
- Mac: **Apple Silicon M2**
- Установлено через Homebrew:
  - `ffmpeg`
  - `whisper-cpp`
- Бинарь транскрипции называется **`whisper-cli`** (НЕ `whisper-cpp`)
- Модель скачана локально:
  - `./models/ggml-medium.bin`
- `whisper-cli` поддерживает форматы: **flac, mp3, ogg, wav** (НЕ поддерживает m4a) → поэтому для m4a нужна нормализация через ffmpeg.

---

## Инструкция для Cursor (копируй как “техзадание”)

**Прочитай** `PRD_Zoom_Meeting_Summarizer_MVP_Local.md` (локальный MVP).  
Мы меняем только слой транскрипции: вместо OpenAI STT используем локальный whisper.cpp через `whisper-cli`.

Мой сетап:
- Mac M2
- Homebrew пакеты: `ffmpeg`, `whisper-cpp` установлены
- Бинарь транскрипции: `whisper-cli`
- Модель: `./models/ggml-medium.bin`
- `whisper-cli` умеет flac/mp3/ogg/wav (m4a не умеет) → любой вход конвертируем в WAV 16k mono через ffmpeg.

### Цель
Добавить локальный backend транскрипции `"whispercpp"` и возможность выбора backend через `.env`.
Текущий OpenAI backend оставить как запасной (не удалять).
**Не** делать сервер. **Не** добавлять облако. **Не** трогать `summarize.py` и `telegram_sender.py`.

### Функциональные требования
1) Пользователь запускает `python3 main.py`  
2) Вводит путь к аудио (m4a/mp3/wav — любой)  
3) Программа создаёт `run_dir` вида `runs/YYYY-MM-DD_HH-mm__<title>/`  
4) Шаг transcribe сохраняет в `run_dir`:
   - `transcript.txt`
   - `transcript.vtt`
   - (опционально) `normalized.wav` сохранять только если включён DEBUG, иначе удалять
5) Возвращать `TranscriptionResult(transcript_text, transcript_vtt)` дальше в пайплайн.

---

## Что нужно изменить в проекте

### A) `.env.example` и `config.py`
Добавь настройки (с дефолтами):
- `TRANSCRIBE_BACKEND=whispercpp` (допустимые значения: `openai` | `whispercpp`)
- `WHISPERCPP_BIN=whisper-cli`
- `WHISPERCPP_MODEL_PATH=./models/ggml-medium.bin`
- `WHISPER_LANGUAGE=ru`
- `FFMPEG_BIN=ffmpeg`
- `NORMALIZE_AUDIO=true`
- `WHISPER_ENABLE_VAD=false` (опционально, на будущее)
- `WHISPER_BEAM_SIZE=5` (опционально)
- `WHISPER_BEST_OF=5` (опционально)

`config.py` должен читать эти переменные из env и предоставлять их через dataclass (или набор getters).

---

### B) `transcribe.py`
1) Сохрани текущую реализацию OpenAI backend как отдельную функцию (например `_transcribe_openai(...)`) **без изменения логики**.
2) Добавь новый локальный backend `_transcribe_whispercpp(...)`:
   - `validate_audio_path()` оставить принимающим `.mp3 .m4a .wav` (как сейчас)
   - Если `NORMALIZE_AUDIO=true`:
     - Конвертировать вход в WAV 16k mono в `run_dir` (или temp):
       - `ffmpeg -y -i <input> -vn -ac 1 -ar 16000 <normalized.wav>`
     - Использовать этот WAV как вход для whisper-cli
   - Иначе (NORMALIZE_AUDIO=false):
     - Если вход не поддерживается `whisper-cli` (не wav/mp3/ogg/flac) → выбросить RuntimeError с подсказкой включить NORMALIZE_AUDIO
   - Запуск `whisper-cli` для генерации txt+vtt:
     - `<WHISPERCPP_BIN> -m <model_path> -f <audio_to_use> -l <lang> -otxt -ovtt -of <run_dir>/transcript`
     - Если заданы `WHISPER_BEAM_SIZE`/`WHISPER_BEST_OF`, добавь `-bs`/`-bo`
     - Если `WHISPER_ENABLE_VAD=true`, добавь `--vad`
   - Прочитать `<run_dir>/transcript.txt` и `<run_dir>/transcript.vtt`
   - Вернуть `TranscriptionResult`
3) `transcribe_audio(...)` должен выбирать backend по `TRANSCRIBE_BACKEND`:
   - `openai` → старый путь
   - `whispercpp` → новый локальный путь
4) Ошибки должны быть понятными:
   - если `whisper-cli` не найден → подсказка `brew install whisper-cpp`
   - если `ffmpeg` не найден → подсказка `brew install ffmpeg`
   - если модель не найдена → подсказка скачать модель и установить `WHISPERCPP_MODEL_PATH`
5) Для локального backend не делать сложные ретраи (он локальный).

**Важно:** добавь аргумент `run_dir: Path` в `transcribe_audio()` (или аналог), чтобы артефакты гарантированно писались в папку текущего запуска.

---

### C) `main.py`
- `run_dir` уже создаётся. Передавай его в `transcribe_audio(..., run_dir=run_dir)`.
- Остальную логику пайплайна не менять.

---

### D) `README.md`
Добавь раздел “Локальная транскрипция (whisper.cpp)”:
1) Установка:
   - `brew install ffmpeg whisper-cpp`
2) Скачивание модели medium:
   - `mkdir -p models`
   - `curl -L -o models/ggml-medium.bin https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-medium.bin`
3) Пример `.env` для локального режима:
   - `TRANSCRIBE_BACKEND=whispercpp`
   - `WHISPERCPP_BIN=whisper-cli`
   - `WHISPERCPP_MODEL_PATH=./models/ggml-medium.bin`
   - `WHISPER_LANGUAGE=ru`
4) Запуск:
   - `python3 main.py`
5) Troubleshooting:
   - command not found / PATH
   - model not found
   - ошибки ffmpeg конвертации

---

## Ограничения
- Никаких серверов, никакого облака, никакого Obsidian.
- Минимальные изменения существующего кода.
- Сначала выведи короткий план (5–8 пунктов), потом внедряй.
- В конце: список изменённых файлов и кратко что изменилось.

---

## Опциональный следующий шаг (рекомендуется)
После внедрения создай `scripts/healthcheck_local_stt.py`, который:
- проверяет наличие `whisper-cli`
- проверяет наличие `ffmpeg`
- проверяет существование файла модели
- делает маленькую проверку (или валидирует команды) и печатает понятные подсказки.
