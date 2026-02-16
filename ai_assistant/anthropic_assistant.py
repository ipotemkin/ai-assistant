"""Ассистент для работы с Anthropic моделями через ProxyAPI."""

import logging
from typing import Any

from .base import Assistant

logger = logging.getLogger(__name__)


class AnthropicAssistant(Assistant):
    """Ассистент для работы с Anthropic моделями (Claude)."""

    def _build_payload(self, messages: list) -> dict:
        """
        Построить payload для Anthropic API.

        Args:
            messages: История сообщений

        Returns:
            Payload для API запроса
        """
        model_id = f"anthropic/{self.model_config['id']}"

        payload: dict[str, Any] = {"model": model_id, "messages": messages}

        if self.model_config.get("supports_thinking"):
            payload["thinking"] = {"type": "enabled", "budget_tokens": 10000}

        return payload

    def _send_api_request(self, payload: dict) -> dict:
        """
        Отправить запрос к Anthropic API.

        Args:
            payload: Payload запроса

        Returns:
            Ответ API
        """
        model_id = payload["model"]
        messages = payload["messages"]
        thinking = payload.get("thinking")

        try:
            return self.client.send_openai_request(
                model_id=model_id, messages=messages, thinking=thinking
            )
        except Exception as e:
            logger.warning("OpenAI-совместимый API не сработал: %s", e)
            # Пробуем нативный Anthropic API
            model_id_clean = self.model_config["id"]
            return self.client.send_anthropic_request(
                model_id=model_id_clean, messages=messages, thinking=thinking
            )

    def _extract_thinking(self, response_data: dict) -> str | None:
        """
        Извлечь рассуждения из ответа Anthropic API.

        Args:
            response_data: Данные ответа API

        Returns:
            Рассуждения или None
        """
        if "choices" not in response_data:
            return self._extract_thinking_native(response_data)

        return self._extract_thinking_openai_format(response_data)

    def _extract_thinking_openai_format(
        self, response_data: dict
    ) -> str | None:
        """
        Извлечь рассуждения из OpenAI-совместимого формата.

        Args:
            response_data: Данные ответа API

        Returns:
            Рассуждения или None
        """
        message_data = response_data["choices"][0]["message"]

        # 1. reasoning_content - прямое поле
        if "reasoning_content" in message_data:
            content = message_data["reasoning_content"]
            return str(content) if content else None

        # 2. thinking_blocks - массив блоков
        if "thinking_blocks" in message_data:
            thinking = self._extract_from_blocks(
                message_data["thinking_blocks"]
            )
            if thinking:
                return thinking

        # 3. Другие возможные поля
        for field in ["thinking", "thinking_content", "reasoning"]:
            if field in message_data:
                content = message_data[field]
                return str(content) if content else None

        # 4. В choices[0]
        if "thinking" in response_data["choices"][0]:
            content = response_data["choices"][0]["thinking"]
            return str(content) if content else None

        # 5. В корне ответа
        if "thinking" in response_data:
            content = response_data["thinking"]
            return str(content) if content else None

        # 6. Content blocks
        if "content" in message_data:
            content_blocks = message_data.get("content", [])
            if isinstance(content_blocks, list):
                for block in content_blocks:
                    if (
                        isinstance(block, dict)
                        and block.get("type") == "thinking"
                    ):
                        return block.get("text", block.get("content", ""))

        return None

    def _extract_thinking_native(self, response_data: dict) -> str | None:
        """
        Извлечь рассуждения из нативного Anthropic формата.

        Args:
            response_data: Данные ответа API

        Returns:
            Рассуждения или None
        """
        content_blocks = response_data.get("content", [])

        for block in content_blocks:
            if block.get("type") == "thinking":
                text = block.get("text", "")
                return str(text) if text else None

        if "thinking" in response_data:
            content = response_data["thinking"]
            return str(content) if content else None

        return None

    def _extract_from_blocks(self, blocks: list[dict]) -> str | None:
        """
        Извлечь рассуждения из массива блоков.

        Args:
            blocks: Массив блоков с рассуждениями

        Returns:
            Рассуждения или None
        """
        if not isinstance(blocks, list) or len(blocks) == 0:
            return None

        thinking_parts = []

        for block in blocks:
            if not isinstance(block, dict):
                continue

            for field in ["thinking", "text", "content"]:
                if field in block:
                    value = block[field]
                    thinking_parts.append(str(value))
                    break

        if thinking_parts:
            return "\n\n".join(thinking_parts)

        return None
