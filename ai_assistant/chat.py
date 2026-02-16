"""Интерактивный чат для AI ассистентов."""

import logging

from .anthropic_assistant import AnthropicAssistant
from .base import BaseAssistant
from .models import MODELS, get_model_config
from .openai_assistant import OpenAIAssistant
from .utils import get_api_key

logger = logging.getLogger(__name__)


class ChatInterface:
    """Интерфейс для интерактивного чата."""

    def __init__(self, api_key: str | None = None):
        """
        Инициализация интерфейса чата.

        Args:
            api_key: API ключ (опционально)
        """
        self.api_key = get_api_key(api_key)
        self.assistant: BaseAssistant | None = None

    def select_model(self) -> None:
        """Интерактивный выбор модели."""
        print("\n" + "=" * 60)
        print("📋 Выберите модель для общения:")
        print("=" * 60)

        for key, model in MODELS.items():
            thinking_mark = " 🧠" if model["supports_thinking"] else ""
            print(f"  {key}. {model['name']}{thinking_mark}")

        print("=" * 60)

        while True:
            choice = input("\nВведите номер модели (1-3): ").strip()

            if choice in MODELS:
                self._create_assistant(choice)
                return
            else:
                print("❌ Неверный выбор. Пожалуйста, введите число от 1 до 3.")

    def _create_assistant(self, model_key: str) -> None:
        """
        Создать ассистента для выбранной модели.

        Args:
            model_key: Ключ модели
        """
        model_config = get_model_config(model_key)
        class_name = model_config["class_name"]

        if class_name == "OpenAIAssistant":
            self.assistant = OpenAIAssistant(self.api_key, model_config)
        elif class_name == "AnthropicAssistant":
            self.assistant = AnthropicAssistant(self.api_key, model_config)
        else:
            raise ValueError(f"Неизвестный класс ассистента: {class_name}")

        print(f"\n✅ Выбрана модель: {model_config['name']}")

        if model_config.get("supports_thinking"):
            print(
                "🧠 Режим рассуждений включен - "
                "вы увидите процесс мышления модели"
            )

        logger.info(
            "Создан ассистент: %s для модели %s",
            class_name,
            model_config["name"],
        )

    def start_chat(self) -> None:
        """Запустить интерактивный чат."""
        if not self.assistant:
            self.select_model()

        if not self.assistant:
            raise ValueError("Ассистент не создан")

        print("\n" + "=" * 60)
        model_name = self.assistant.model_config["name"]
        print(f"🤖 Ассистент {model_name} готов к общению!")
        print("=" * 60)
        print(
            "Введите ваше сообщение (или 'quit'/'exit' для выхода, "
            "'clear' для очистки истории):"
        )
        print("Для смены модели введите 'model' или 'switch'\n")

        while True:
            try:
                user_input = self._get_user_input()

                if not user_input:
                    continue

                if self._handle_command(user_input):
                    continue

                self._process_message(user_input)

            except KeyboardInterrupt:
                print("\n\nПрервано пользователем. До свидания! 👋")
                break
            except Exception as e:
                logger.error("Ошибка в чате: %s", e)
                print(f"\n❌ Ошибка: {e}\n")

    def _get_user_input(self) -> str:
        """
        Получить ввод от пользователя.

        Returns:
            Введенная строка
        """
        return input("Вы: ").strip()

    def _handle_command(self, user_input: str) -> bool:
        """
        Обработать команду пользователя.

        Args:
            user_input: Ввод пользователя

        Returns:
            True если команда обработана, False иначе
        """
        command = user_input.lower()

        if command in ["quit", "exit", "q"]:
            print("\nДо свидания! 👋")
            return True

        if command in ["model", "switch", "change"]:
            self.select_model()
            print("\nПродолжаем общение с новой моделью...\n")
            return True

        if command in ["clear", "reset"]:
            if self.assistant:
                self.assistant.clear_history()
                print("История диалога очищена.\n")
            return True

        return False

    def _process_message(self, user_input: str) -> None:
        """
        Обработать сообщение пользователя.

        Args:
            user_input: Сообщение пользователя
        """
        if not self.assistant:
            raise ValueError("Ассистент не создан")

        print("\n🤖 Ассистент: ", end="", flush=True)

        response, thinking = self.assistant.send_message(user_input)

        if thinking:
            self._display_thinking(thinking)

        print(response)
        print()

    def _display_thinking(self, thinking: str) -> None:
        """
        Отобразить рассуждения модели.

        Args:
            thinking: Текст рассуждений
        """
        print("\n" + "🧠 " + "=" * 56)
        print("🧠 РАССУЖДЕНИЯ CLAUDE:")
        print("🧠 " + "=" * 56)
        print(thinking)
        print("🧠 " + "=" * 56)
        print("\n💬 ОТВЕТ:")
