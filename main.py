#!/usr/bin/env python3
"""
Ассистент для общения с языковой моделью GPT-4o через ProxyAPI.
Поддерживает режим диалога с сохранением контекста.
"""

import json
import os
from typing import List, Dict

import requests
from dotenv import load_dotenv

load_dotenv()


class AIAssistant:
    """Ассистент для общения с GPT-4o через ProxyAPI."""
    
    def __init__(self, api_key: str = None):
        """
        Инициализация ассистента.
        
        Args:
            api_key: API ключ для ProxyAPI. Если не указан, будет взят из переменной окружения PROXYAPI_KEY.
        """
        self.api_url = "https://api.proxyapi.ru/openai/v1/chat/completions"
        self.model = "gpt-4o"
        self.api_key = api_key or os.getenv("PROXYAPI_KEY")
        
        if not self.api_key:
            raise ValueError(
                "API ключ не найден. Укажите его через параметр api_key "
                "или установите переменную окружения PROXYAPI_KEY"
            )
        
        # История диалога для сохранения контекста
        self.conversation_history: List[Dict[str, str]] = []
    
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
    
    def send_message(self, user_message: str) -> str:
        """
        Отправить сообщение модели и получить ответ.
        
        Args:
            user_message: Сообщение пользователя
            
        Returns:
            Ответ от модели
        """
        # Добавляем сообщение пользователя в историю
        self.add_message("user", user_message)
        
        # Формируем запрос
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        
        payload = {
            "model": self.model,
            "messages": self.conversation_history
        }
        
        try:
            # Отправляем запрос
            response = requests.post(
                self.api_url,
                headers=headers,
                json=payload,
                timeout=60
            )
            response.raise_for_status()
            
            # Парсим ответ
            data = response.json()
            
            # Извлекаем ответ модели
            assistant_message = data["choices"][0]["message"]["content"]
            
            # Добавляем ответ в историю для сохранения контекста
            self.add_message("assistant", assistant_message)
            
            return assistant_message
            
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
    
    def start_chat(self):
        """Запустить интерактивный чат."""
        print("=" * 60)
        print("🤖 Ассистент GPT-4o готов к общению!")
        print("=" * 60)
        print("Введите ваше сообщение (или 'quit'/'exit' для выхода, 'clear' для очистки истории):")
        print()
        
        while True:
            try:
                # Получаем ввод от пользователя
                user_input = input("Вы: ").strip()
                
                # Проверяем команды выхода
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("\nДо свидания! 👋")
                    break
                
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
                response = self.send_message(user_input)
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
        
        # Запускаем чат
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
