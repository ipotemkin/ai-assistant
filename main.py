#!/usr/bin/env python3
"""
Ассистент для общения с языковыми моделями через ProxyAPI.
Поддерживает GPT-4o и Claude с режимом рассуждений.
Поддерживает режим диалога с сохранением контекста.
"""

# Настройка логирования
# Можно изменить уровень через переменную окружения LOG_LEVEL
import os
import sys

from ai_assistant import ChatInterface, setup_logging

log_level = os.getenv("LOG_LEVEL", "INFO")
setup_logging(log_level)


def main():
    """Главная функция для запуска ассистента."""
    try:
        chat = ChatInterface()
        chat.start_chat()

    except ValueError as e:
        print(f"❌ Ошибка инициализации: {e}")
        print("\nУкажите API ключ одним из способов:")
        print(
            "1. Установите переменную окружения: export PROXYAPI_KEY='ваш_ключ'"
        )
        print(
            "2. Передайте ключ при создании: ChatInterface(api_key='ваш_ключ')"
        )
        sys.exit(1)

    except Exception as e:
        print(f"❌ Неожиданная ошибка: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
