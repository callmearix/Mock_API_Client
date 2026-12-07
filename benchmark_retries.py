import time

from embedding_client import get_embedding


REQUESTS_COUNT = 100

CONFIGS = [
    {
        "name": "Без повторов",
        "max_retries": 0,
        "initial_delay": 0,
        "multiplier": 2,
        "timeout": 2,
    },
    {
        "name": "2 повтора, задержка 0.1",
        "max_retries": 2,
        "initial_delay": 0.1,
        "multiplier": 2,
        "timeout": 2,
    },
    {
        "name": "3 повтора, задержка 0.05",
        "max_retries": 3,
        "initial_delay": 0.05,
        "multiplier": 2,
        "timeout": 2,
    },
]


def run_benchmark(config):
    failed_requests = 0
    start_time = time.perf_counter()

    for number in range(REQUESTS_COUNT):
        try:
            get_embedding(
                f"benchmark text {number}",
                config,
            )
        except RuntimeError:
            failed_requests += 1

    total_time = time.perf_counter() - start_time
    average_time = total_time / REQUESTS_COUNT

    return total_time, average_time, failed_requests


if __name__ == "__main__":
    print(f"Количество запросов в каждом режиме: {REQUESTS_COUNT}")
    print()

    print(
        f"{'Режим':<30}"
        f"{'Общее время, с':<18}"
        f"{'Среднее, с':<15}"
        f"{'Ошибки':<10}"
    )

    print("-" * 73)

    for config in CONFIGS:
        total, average, failed = run_benchmark(config)

        print(
            f"{config['name']:<30}"
            f"{total:<18.3f}"
            f"{average:<15.4f}"
            f"{failed:<10}"
        )
