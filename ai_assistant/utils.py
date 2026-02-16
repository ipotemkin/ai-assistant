"""Утилиты для AI ассистентов."""

import logging
import os

from dotenv import load_dotenv

# Загружаем переменные окружения
load_dotenv()

# Настройка логирования
logger = logging.getLogger(__name__)


def setup_logging(level: str = "INFO") -> None:
    """
    Настроить логирование для приложения.

    Args:
        level: Уровень логирования (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    """
    log_level = getattr(logging, level.upper(), logging.INFO)

    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    logger.info(f"Логирование настроено на уровень: {level}")


def get_api_key(
    api_key: str | None = None, env_var: str = "PROXYAPI_KEY"
) -> str:
    """
    Получить API ключ из параметра или переменной окружения.

    Args:
        api_key: API ключ, переданный напрямую
        env_var: Имя переменной окружения

    Returns:
        API ключ

    Raises:
        ValueError: Если ключ не найден
    """
    key = api_key or os.getenv(env_var)

    if not key:
        raise ValueError(
            f"API ключ не найден. Укажите его через параметр api_key "
            f"или установите переменную окружения {env_var}"
        )

    return key
