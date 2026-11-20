from enum import Enum

import numpy as np


def newtons(f, df, x_0, tolerance=1e-10, max_iter=100):
    x_buffer = [x_0]

    while len(x_buffer) <= max_iter:
        x_current = x_buffer[-1]
        x_diff = f(x_current) / df(x_current)
        x_buffer.append(x_current - x_diff)

        if np.abs(x_diff) < tolerance:
            break

    return np.array(x_buffer)


def integral(
    f, a: float, b: float, tolerance: float, max_iter: int
) -> tuple[float, int]:
    i = 1
    current = simpsons(f, a, b, 2**i)

    while i < max_iter:
        i += 1
        previous = current
        current = simpsons(f, a, b, 2**i)

        if np.abs(previous - current) < tolerance:
            break

    return (current, i)


def simpsons(f, a: float, b: float, n: int) -> float:
    t_1 = trapezoidal(f, a, b, n // 2)
    t_2 = trapezoidal(f, a, b, n)
    return (4 * t_2 - t_1) / 3.0


def trapezoidal(f, a: float, b: float, n: int) -> float:
    width = (b - a) / n
    x = a + width * np.arange(n + 1)
    y = f(x)

    # All but the first and last value have two halves present.
    return width * (np.sum(y) - (y[0] + y[n]) / 2.0)


# n - number of segments.
def polygon_chain(f, a: float, b: float, n) -> float:
    # sum(sqrt(delta_x^2 + delta_y^2))
    # delta_x = np.diff(x)
    # delta_y = np.diff(f(x))

    # n segments requires n + 1 points
    x = np.linspace(a, b, n + 1)

    return np.sum(np.sqrt(np.diff(x) ** 2 + np.diff(f(x)) ** 2))


class Method(Enum):
    Left = 0
    Right = 1
    Center = 2


def riemann(f, a: float, b: float, n: int, method: Method = Method.Center) -> float:
    width = (b - a) / n
    x = None

    match method:
        case Method.Left:
            x = a + width * np.arange(n)
        case Method.Right:
            x = a + width * np.arange(1, n + 1)
            print()
        case Method.Center:
            # x = a + h/2 + h * n <==> a + h(n + 1/2)
            x = a + width * (np.arange(n) + 1 / 2)

    return width * np.sum(f(x))
