# Используем официальный образ Python (версия 3.11)
FROM python:3.11-slim

# Устанавливаем системные зависимости (для matplotlib, torchvision и установки uv)
RUN apt-get update && apt-get install -y \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Устанавливаем uv через официальный установщик (обходим проблему с ghcr.io)
RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin INSTALLER_NO_MODIFY_PATH=1 sh

# Устанавливаем рабочую директорию
WORKDIR /app

# Копируем файлы зависимостей
COPY pyproject.toml uv.lock ./

# Синхронизируем зависимости
RUN uv sync --frozen

# Копируем весь остальной код
COPY . .

# Устанавливаем переменную окружения для корректной работы matplotlib без дисплея
ENV MPLBACKEND=Agg

# Команда по умолчанию
CMD ["uv", "run", "python", "--help"]
