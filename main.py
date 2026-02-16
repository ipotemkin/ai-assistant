#!/usr/bin/env python3
"""
Ассистент для общения с языковыми моделями через ProxyAPI.
Поддерживает GPT-4o и Claude с режимом рассуждений.
Поддерживает режим диалога с сохранением контекста.
"""

import json
import os
from typing import List, Dict, Optional, Tuple

import requests
from dotenv import load_dotenv

load_dotenv()


class AIAssistant:
    """Ассистент для общения с языковыми моделями через ProxyAPI."""
    
    # Доступные модели
    MODELS = {
        "1": {
            "name": "GPT-4o",
            "id": "gpt-4o",
            "provider": "openai",
            "supports_thinking": False
        },
        "2": {
            "name": "Claude 4.5 Sonnet (с рассуждениями)",
            "id": "claude-sonnet-4-5",
            "provider": "anthropic",
            "supports_thinking": True
        },
        "3": {
            "name": "Claude 4 Opus (с рассуждениями)",
            "id": "claude-opus-4-6",
            "provider": "anthropic",
            "supports_thinking": True
        }
    }
    
    def __init__(self, api_key: str = None, model_id: str = None):
        """
        Инициализация ассистента.
        
        Args:
            api_key: API ключ для ProxyAPI. Если не указан, будет взят из переменной окружения PROXYAPI_KEY.
            model_id: ID модели для использования. Если не указан, будет выбран пользователем.
        """
        self.api_key = api_key or os.getenv("PROXYAPI_KEY")
        
        if not self.api_key:
            raise ValueError(
                "API ключ не найден. Укажите его через параметр api_key "
                "или установите переменную окружения PROXYAPI_KEY"
            )
        
        # Выбираем модель
        if model_id:
            self.model_config = next(
                (m for m in self.MODELS.values() if m["id"] == model_id),
                self.MODELS["1"]
            )
        else:
            self.model_config = None  # Будет выбрана пользователем
        
        # История диалога для сохранения контекста
        self.conversation_history: List[Dict[str, str]] = []
    
    def set_model(self, model_key: str):
        """
        Установить модель по ключу.
        
        Args:
            model_key: Ключ модели из MODELS (например, "1", "2", "3")
        """
        if model_key in self.MODELS:
            self.model_config = self.MODELS[model_key]
        else:
            raise ValueError(f"Неизвестный ключ модели: {model_key}")
    
    def add_message(self, role: str, content: str):
        """
        Добавить сообщение в историю диалога.
        
        Args:
            role: Роль отправителя ('user' или 'assistant')
            content: Содержимое сообщения
        """
        self.conversation_history.append({
            "role": role,
            "content": content
        })
    
    def send_message(self, user_message: str) -> Tuple[str, Optional[str]]:
        """
        Отправить сообщение модели и получить ответ.
        
        Args:
            user_message: Сообщение пользователя
            
        Returns:
            Tuple[ответ_модели, рассуждения_или_None]
        """
        if not self.model_config:
            raise ValueError("Модель не выбрана. Используйте set_model() или выберите модель при запуске.")
        
        # Добавляем сообщение пользователя в историю
        self.add_message("user", user_message)
        
        # Формируем заголовки
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        
        # Выбираем правильный endpoint и формат модели
        # Согласно документации ProxyAPI, для Anthropic используется OpenAI-совместимый API
        # с endpoint: https://openai.api.proxyapi.ru/v1/chat/completions
        # и форматом модели: anthropic/claude-*
        if self.model_config["provider"] == "anthropic":
            # OpenAI-совместимый API для Anthropic
            api_url = "https://openai.api.proxyapi.ru/v1/chat/completions"
            model_id = f"anthropic/{self.model_config['id']}"
        else:
            # Для OpenAI используем стандартный endpoint
            api_url = "https://api.proxyapi.ru/openai/v1/chat/completions"
            model_id = self.model_config["id"]
        
        payload = {
            "model": model_id,
            "messages": self.conversation_history
        }
        
        # Включаем режим рассуждений для Claude, если поддерживается
        if self.model_config["supports_thinking"]:
            payload["thinking"] = {
                "type": "enabled",
                "budget_tokens": 10000
            }
        
        try:
            # Отладочный вывод (можно закомментировать после проверки)
            # print(f"\n🔍 DEBUG: Отправка запроса к {api_url}")
            # print(f"🔍 DEBUG: Модель: {model_id}")
            # print(f"🔍 DEBUG: Payload: {json.dumps(payload, ensure_ascii=False, indent=2)}\n")
            
            # Отправляем запрос
            response = requests.post(
                api_url,
                headers=headers,
                json=payload,
                timeout=120  # Увеличиваем таймаут для Claude с рассуждениями
            )
            
            # Если ошибка, пробуем альтернативный endpoint для Anthropic
            if response.status_code != 200 and self.model_config["provider"] == "anthropic":
                error_data = response.json() if response.text else {}
                # print(f"⚠️ Первая попытка не удалась, пробуем альтернативный endpoint...")
                
                # Пробуем нативный Anthropic endpoint
                api_url_alt = "https://api.proxyapi.ru/anthropic/v1/messages"
                payload_alt = {
                    "model": self.model_config["id"],  # Без префикса для нативного API
                    "max_tokens": 4096,
                    "messages": self.conversation_history
                }
                
                if self.model_config["supports_thinking"]:
                    payload_alt["thinking"] = {
                        "type": "enabled",
                        "budget_tokens": 10000
                    }
                
                # print(f"🔍 DEBUG: Альтернативный запрос к {api_url_alt}")
                # print(f"🔍 DEBUG: Payload: {json.dumps(payload_alt, ensure_ascii=False, indent=2)}\n")
                
                response = requests.post(
                    api_url_alt,
                    headers=headers,
                    json=payload_alt,
                    timeout=120
                )
            
            # Если ошибка, выводим больше информации
            if response.status_code != 200:
                error_data = response.json() if response.text else {}
                error_msg = f"Ошибка API (код {response.status_code})"
                if "detail" in error_data:
                    error_msg += f": {error_data['detail']}"
                elif "error" in error_data:
                    error_msg += f": {error_data.get('error', {}).get('message', 'Unknown error')}"
                elif "message" in error_data:
                    error_msg += f": {error_data['message']}"
                raise Exception(error_msg)
            
            response.raise_for_status()
            
            # Парсим ответ
            data = response.json()
            
            # Отладочный вывод структуры ответа (можно закомментировать после проверки)
            # print(f"🔍 DEBUG: Структура ответа: {json.dumps(list(data.keys()), ensure_ascii=False)}")
            # if "choices" in data:
            #     print(f"🔍 DEBUG: Структура choices[0]: {json.dumps(list(data['choices'][0].keys()), ensure_ascii=False)}")
            #     if "message" in data["choices"][0]:
            #         print(f"🔍 DEBUG: Структура message: {json.dumps(list(data['choices'][0]['message'].keys()), ensure_ascii=False)}")
            
            # Обрабатываем ответ в зависимости от формата API
            # OpenAI-совместимый формат
            if "choices" in data:
                message_data = data["choices"][0]["message"]
                assistant_message = message_data.get("content", "")
                
                # Извлекаем рассуждения, если они есть
                # Проверяем все возможные места, где могут быть рассуждения
                thinking_content = None
                
                # 1. reasoning_content - прямое поле с рассуждениями (ProxyAPI формат)
                if "reasoning_content" in message_data:
                    thinking_content = message_data["reasoning_content"]
                
                # 2. thinking_blocks - массив блоков с рассуждениями (ProxyAPI формат)
                if not thinking_content and "thinking_blocks" in message_data:
                    thinking_blocks = message_data.get("thinking_blocks", [])
                    if isinstance(thinking_blocks, list) and len(thinking_blocks) > 0:
                        # Собираем все рассуждения из блоков
                        thinking_parts = []
                        for block in thinking_blocks:
                            if isinstance(block, dict):
                                # Проверяем поле "thinking" в блоке
                                if "thinking" in block:
                                    thinking_parts.append(block["thinking"])
                                elif "text" in block:
                                    thinking_parts.append(block["text"])
                                elif "content" in block:
                                    thinking_parts.append(block["content"])
                        
                        if thinking_parts:
                            thinking_content = "\n\n".join(thinking_parts)
                
                # 3. В message напрямую (другие возможные форматы)
                if not thinking_content and "thinking" in message_data:
                    thinking_content = message_data["thinking"]
                elif not thinking_content and "thinking_content" in message_data:
                    thinking_content = message_data["thinking_content"]
                elif not thinking_content and "reasoning" in message_data:
                    thinking_content = message_data["reasoning"]
                
                # 4. В choices[0] напрямую
                if not thinking_content and "thinking" in data["choices"][0]:
                    thinking_content = data["choices"][0].get("thinking", "")
                
                # 5. В корне ответа
                if not thinking_content and "thinking" in data:
                    thinking_content = data.get("thinking", "")
                
                # 6. Проверяем, может быть это массив content blocks
                if not thinking_content and "content" in message_data:
                    content_blocks = message_data.get("content", [])
                    if isinstance(content_blocks, list):
                        for block in content_blocks:
                            if isinstance(block, dict) and block.get("type") == "thinking":
                                thinking_content = block.get("text", block.get("content", ""))
                                break
            else:
                # Нативный Anthropic API формат
                content_blocks = data.get("content", [])
                assistant_message = ""
                thinking_content = None
                
                for block in content_blocks:
                    if block.get("type") == "text":
                        assistant_message += block.get("text", "")
                    elif block.get("type") == "thinking":
                        thinking_content = block.get("text", "")
                
                # Если thinking не в content, проверяем другие поля
                if not thinking_content and "thinking" in data:
                    thinking_content = data.get("thinking", "")
            
            # Добавляем ответ в историю для сохранения контекста
            self.add_message("assistant", assistant_message)
            
            return assistant_message, thinking_content
            
        except requests.exceptions.RequestException as e:
            error_msg = f"Ошибка при запросе к API: {e}"
            if hasattr(e, 'response') and e.response is not None:
                try:
                    error_data = e.response.json()
                    error_msg += f"\nДетали: {json.dumps(error_data, ensure_ascii=False, indent=2)}"
                except:
                    error_msg += f"\nСтатус код: {e.response.status_code}"
            raise Exception(error_msg)
    
    def clear_history(self):
        """Очистить историю диалога."""
        self.conversation_history = []
    
    def select_model(self):
        """Интерактивный выбор модели."""
        print("\n" + "=" * 60)
        print("📋 Выберите модель для общения:")
        print("=" * 60)
        for key, model in self.MODELS.items():
            thinking_mark = " 🧠" if model["supports_thinking"] else ""
            print(f"  {key}. {model['name']}{thinking_mark}")
        print("=" * 60)
        
        while True:
            choice = input("\nВведите номер модели (1-3): ").strip()
            if choice in self.MODELS:
                self.set_model(choice)
                print(f"\n✅ Выбрана модель: {self.model_config['name']}")
                if self.model_config["supports_thinking"]:
                    print("🧠 Режим рассуждений включен - вы увидите процесс мышления модели")
                return
            else:
                print("❌ Неверный выбор. Пожалуйста, введите число от 1 до 3.")
    
    def start_chat(self):
        """Запустить интерактивный чат."""
        # Если модель не выбрана, предлагаем выбрать
        if not self.model_config:
            self.select_model()
        
        print("\n" + "=" * 60)
        model_name = self.model_config['name']
        print(f"🤖 Ассистент {model_name} готов к общению!")
        print("=" * 60)
        print("Введите ваше сообщение (или 'quit'/'exit' для выхода, 'clear' для очистки истории):")
        print("Для смены модели введите 'model' или 'switch'\n")
        
        while True:
            try:
                # Получаем ввод от пользователя
                user_input = input("Вы: ").strip()
                
                # Проверяем команды выхода
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("\nДо свидания! 👋")
                    break
                
                # Проверяем команду смены модели
                if user_input.lower() in ['model', 'switch', 'change']:
                    self.select_model()
                    print("\nПродолжаем общение с новой моделью...\n")
                    continue
                
                # Проверяем команду очистки истории
                if user_input.lower() in ['clear', 'reset']:
                    self.clear_history()
                    print("История диалога очищена.\n")
                    continue
                
                # Пропускаем пустые сообщения
                if not user_input:
                    continue
                
                # Отправляем сообщение и получаем ответ
                print("\n🤖 Ассистент: ", end="", flush=True)
                response, thinking = self.send_message(user_input)
                
                # Выводим рассуждения, если они есть
                if thinking:
                    print("\n" + "🧠 " + "=" * 56)
                    print("🧠 РАССУЖДЕНИЯ CLAUDE:")
                    print("🧠 " + "=" * 56)
                    print(thinking)
                    print("🧠 " + "=" * 56)
                    print("\n💬 ОТВЕТ:")
                
                print(response)
                print()
                
            except KeyboardInterrupt:
                print("\n\nПрервано пользователем. До свидания! 👋")
                break
            except Exception as e:
                print(f"\n❌ Ошибка: {e}\n")


def main():
    """Главная функция для запуска ассистента."""
    try:
        # Создаем экземпляр ассистента
        assistant = AIAssistant()
        
        # Запускаем чат (модель будет выбрана интерактивно)
        assistant.start_chat()
        
    except ValueError as e:
        print(f"❌ Ошибка инициализации: {e}")
        print("\nУкажите API ключ одним из способов:")
        print("1. Установите переменную окружения: export PROXYAPI_KEY='ваш_ключ'")
        print("2. Передайте ключ при создании: AIAssistant(api_key='ваш_ключ')")
    except Exception as e:
        print(f"❌ Неожиданная ошибка: {e}")


if __name__ == "__main__":
    main()
