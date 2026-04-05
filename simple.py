import time
import random


def say_hello(name: str) -> str:
    result = f"Hello, {name}!"
    print(f"  say_hello({name!r}) → {result!r}")
    return result


def add_numbers(a: float, b: float) -> float:
    result = a + b
    print(f"  add_numbers({a}, {b}) → {result}")
    return result


def slow_operation(label: str = "work") -> str:
    time.sleep(random.uniform(0.1, 0.3))  # step 1
    time.sleep(random.uniform(0.2, 0.5))  # step 2
    time.sleep(random.uniform(0.05, 0.1)) # step 3

    result = f"Completed '{label}'"
    print(f"  slow_operation({label!r}) → {result!r}")
    return result


def risky_operation(number: int) -> str:
    time.sleep(0.05)

    if number % 2 != 0:
        raise ValueError(f"Odd numbers not allowed: {number}")

    result = f"Processed {number} successfully"
    print(f"  risky_operation({number}) → OK")
    return result


if __name__ == "__main__":
    run = 0
    while True:
        run += 1
        print(f"\n── Round {run} ──────────────────────────────────")

        say_hello("Alice")
        say_hello("Bob")

        add_numbers(10, 5)
        add_numbers(random.uniform(1, 100), random.uniform(1, 100))

        slow_operation("data sync")

        for n in [2, 3, 4, 7]:
            try:
                risky_operation(n)
            except ValueError:
                pass

        print(f"\n  → Waiting 5s before next round...")
        time.sleep(5)