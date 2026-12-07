import time
import requests

URL = "http://127.0.0.1:8001/embed"


def get_embedding(text, retry_config=None):
    if retry_config is None:
        retry_config = {}

    max_retries = retry_config.get("max_retries", 2)
    initial_delay = retry_config.get("initial_delay", 1)
    multiplier = retry_config.get("multiplier", 2)
    timeout = retry_config.get("timeout", 2)

    delay = initial_delay

    for attempt in range(max_retries + 1):
        try:
            response = requests.post(
                URL,
                json={"text": text},
                timeout=timeout
            )

            response.raise_for_status()

            data = response.json()
            return data["embedding"]

        except requests.exceptions.Timeout as error:
            error_message = f"Таймаут запроса: {error}"

        except requests.exceptions.ConnectionError as error:
            error_message = f"Ошибка подключения: {error}"

        except requests.exceptions.HTTPError as error:
            status_code = error.response.status_code

            if status_code not in (429, 500, 502, 503):
                raise

            error_message = f"Временная HTTP-ошибка: {status_code}"

        if attempt == max_retries:
            raise RuntimeError(
                f"Не удалось получить embedding после "
                f"{attempt + 1} попыток. {error_message}"
            )

        print(
            f"Попытка {attempt + 1} не удалась: {error_message}. "
            f"Повтор через {delay} сек."
        )

        time.sleep(delay)
        delay *= multiplier


if __name__ == "__main__":
    test_texts = [
        "Привет, мир!",
        "Как дела?",
        "error429",
        "error500",
        "error502",
        "error503",
        "timeout",
    ]

    for text in test_texts:
        print(f"\nТекст: {text}")

        try:
            embedding = get_embedding(
                text,
                {
                    "max_retries": 2,
                    "initial_delay": 1,
                    "multiplier": 2,
                    "timeout": 2,
                },
            )

            print(f"Успех! Размер embedding: {len(embedding)}")
            print(f"Первые 5 чисел: {embedding[:5]}")

        except RuntimeError as error:
            print(f"Запрос завершился ошибкой: {error}")

        except requests.exceptions.RequestException as error:
            print(f"HTTP-запрос завершился ошибкой: {error}")
