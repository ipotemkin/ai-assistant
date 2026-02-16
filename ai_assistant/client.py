"""Клиент для работы с API ProxyAPI."""

import json
import logging
from http import HTTPStatus
from typing import Any

import requests

logger = logging.getLogger(__name__)


class APIClient:
    """Клиент для работы с ProxyAPI."""

    OPENAI_ENDPOINT = "https://api.proxyapi.ru/openai/v1/chat/completions"
    OPENAI_COMPATIBLE_ENDPOINT = (
        "https://openai.api.proxyapi.ru/v1/chat/completions"
    )
    ANTHROPIC_ENDPOINT = "https://api.proxyapi.ru/anthropic/v1/messages"

    def __init__(self, api_key: str, timeout: int = 120):
        """
        Инициализация клиента.

        Args:
            api_key: API ключ для ProxyAPI
            timeout: Таймаут запроса в секундах
        """
        self.api_key = api_key
        self.timeout = timeout
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    def _make_request(
        self, url: str, payload: dict[str, Any], use_alt_endpoint: bool = False
    ) -> requests.Response | None:
        """
        Выполнить HTTP запрос к API.

        Args:
            url: URL endpoint
            payload: Данные запроса
            use_alt_endpoint: Использовать альтернативный endpoint при ошибке

        Returns:
            Response объект
        """
        logger.debug("Отправка запроса к %s", url)
        logger.debug(
            "Payload: %s",
            json.dumps(payload, ensure_ascii=False, indent=2),
        )

        try:
            response = requests.post(
                url, headers=self.headers, json=payload, timeout=self.timeout
            )

            if response.status_code != HTTPStatus.OK and use_alt_endpoint:
                logger.warning(
                    "Первая попытка не удалась (код %s), "
                    "пробуем альтернативный endpoint",
                    response.status_code,
                )
                return None

            return response

        except requests.exceptions.RequestException as e:
            logger.error("Ошибка при запросе к %s: %s", url, e)
            raise

    def send_openai_request(
        self,
        model_id: str,
        messages: list,
        thinking: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Отправить запрос через OpenAI-совместимый API.

        Args:
            model_id: ID модели
            messages: История сообщений
            thinking: Параметры рассуждений (опционально)

        Returns:
            Ответ API
        """
        payload: dict[str, Any] = {"model": model_id, "messages": messages}

        if thinking:
            payload["thinking"] = thinking

        response = self._make_request(self.OPENAI_COMPATIBLE_ENDPOINT, payload)

        if response is None:
            # Пробуем стандартный OpenAI endpoint
            response = self._make_request(self.OPENAI_ENDPOINT, payload)

        if response is None:
            raise Exception("Не удалось выполнить запрос к API")

        return self._handle_response(response)

    def send_anthropic_request(
        self,
        model_id: str,
        messages: list,
        thinking: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Отправить запрос через нативный Anthropic API.

        Args:
            model_id: ID модели (без префикса)
            messages: История сообщений
            thinking: Параметры рассуждений (опционально)

        Returns:
            Ответ API
        """
        payload = {"model": model_id, "max_tokens": 4096, "messages": messages}

        if thinking:
            payload["thinking"] = thinking

        response = self._make_request(self.ANTHROPIC_ENDPOINT, payload)

        if response is None:
            raise Exception("Не удалось выполнить запрос к API")

        return self._handle_response(response)

    def _handle_response(self, response: requests.Response) -> dict[str, Any]:
        """
        Обработать ответ API.

        Args:
            response: Response объект

        Returns:
            Распарсенный JSON ответ

        Raises:
            Exception: При ошибке API
        """
        if response.status_code != 200:
            error_data = response.json() if response.text else {}
            error_msg = self._format_error(error_data, response.status_code)
            logger.error(error_msg)
            raise Exception(error_msg)

        response.raise_for_status()
        result: dict[str, Any] = response.json()
        return result

    def _format_error(
        self, error_data: dict[str, Any], status_code: int
    ) -> str:
        """
        Форматировать сообщение об ошибке.

        Args:
            error_data: Данные об ошибке
            status_code: HTTP статус код

        Returns:
            Отформатированное сообщение об ошибке
        """
        error_msg = f"Ошибка API (код {status_code})"

        if "detail" in error_data:
            error_msg += f": {error_data['detail']}"
        elif "error" in error_data:
            error_obj = error_data.get("error", {})
            if isinstance(error_obj, dict):
                error_msg += f": {error_obj.get('message', 'Unknown error')}"
            else:
                error_msg += f": {error_obj}"
        elif "message" in error_data:
            error_msg += f": {error_data['message']}"

        return error_msg
