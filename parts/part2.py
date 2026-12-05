import matplotlib.pyplot as plt
import numpy as np
import tabulate as tab
from common import (
    integral,
    newtons,
    polygon_chain,
    riemann,
    simpsons,
    trapezoidal,
)


class Functions:
    @staticmethod
    def f(x):
        return 3 - x**2

    @staticmethod
    def df(x):
        return -2 * x

    @staticmethod
    def g(x):
        return np.e ** (x / 2)

    @staticmethod
    def dg(x):
        return np.e ** (x / 2) / 2

    # Primitive for (f-g)
    @staticmethod
    def primitive(x):
        return 3 * x - x**3 / 3 - 2 * np.e ** (x / 2)

    # Primitive for (f^2-g^2)
    @staticmethod
    def volume_primitive(x):
        return 9 * x - 2 * x**3 + x**5 / 5 - np.e**x

    @staticmethod
    def intersections():
        f = lambda x: Functions.f(x) - Functions.g(x)
        df = lambda x: Functions.df(x) - Functions.dg(x)
        approximator = lambda x_0: newtons(f, df, x_0, 1e-12)[-1]
        return (approximator(-2), approximator(2))


def part_1_a():
    x = np.linspace(-3, 3, 100)

    plt.plot(x, Functions.f(x))
    plt.plot(x, Functions.g(x))
    plt.show()

    # Ser ut att skära varandra i x = -1.6 och x = 1.1.
    # f > g inom det intervallet.


def part_1_b():
    (a, b) = Functions.intersections()
    print(f"a: {a}, b: {b}")


def part_1_c():
    (a, b) = Functions.intersections()

    f = lambda x: Functions.f(x) - Functions.g(x)
    (area, _) = integral(f, a, b, 1e-10, 30)

    exact = Functions.primitive(b) - Functions.primitive(a)

    print(f"area: {area}, exact: {exact}, error: {np.abs(area - exact)}")


def part_1_d():
    (a, b) = Functions.intersections()

    f = lambda x: Functions.f(x) ** 2 - Functions.g(x) ** 2
    volume = np.pi * integral(f, a, b, 1e-10, 30)[0]

    exact = np.pi * (Functions.volume_primitive(b) - Functions.volume_primitive(a))

    print(f"area: {volume}, exact: {exact}, error: {np.abs(volume - exact)}")


def part_2_a():
    f = lambda x: x**2
    expected = np.sqrt(5) / 2 + np.log(2 + np.sqrt(5)) / 4
    error = lambda n: polygon_chain(f, 0, 1, n) - expected
    n = [2**i for i in range(2, 6)]

    print(
        tab.tabulate(
            [(n, error(n)) for n in n],
            headers=["n", "polygon chain"],
            tablefmt="simple_outline",
            floatfmt=".1e",
        )
    )


def part_2_b():
    expected = 1.5478656546836
    n = 2 ** np.arange(1, 11)

    f = lambda x: x**3
    chain_approx = lambda n: polygon_chain(f, 0, 1, n)
    chain_errors = [np.abs(chain_approx(n) - expected) for n in n]

    step = lambda x: np.sqrt(1 + 9 * x**4)
    simpson_approx = lambda n: simpsons(step, 0, 1, n)
    simpson_errors = [np.abs(simpson_approx(n) - expected) for n in n]

    _fig, ax = plt.subplots()
    ax.loglog(n, chain_errors, "o-", label="Polygon Chain")
    ax.loglog(n, simpson_errors, "o-", label="Simpson")

    ax.set_xlabel("x")
    ax.set_ylabel("error")
    ax.grid(True)
    ax.legend()
    plt.show()


def part_2_c():
    expected = 9.6884482205

    # x = 2cos(t) => x' = -2sin(t)
    # y = sin(t) => y' = cos(t)
    f = lambda t: np.sqrt(4 * np.sin(t) ** 2 + np.cos(t) ** 2)

    error_fn = lambda integrator, n: np.abs(expected - integrator(f, 0, 2 * np.pi, n))

    n = [2**n for n in range(2, 7)]
    rows = [[n, error_fn(trapezoidal, n), error_fn(simpsons, n)] for n in n]

    print(
        tab.tabulate(
            rows,
            headers=["n", "trapezoidal", "simpsons"],
            tablefmt="simple_outline",
            floatfmt=".1e",
        )
    )


def part_3_a():
    f = lambda x: np.e ** -(x**2)
    expected = np.sqrt(np.pi) / 2

    error = lambda n: np.abs(integral(f, 0, n, 1e-12, 30)[0] - expected)

    rows = [(n, error(n)) for n in range(1, 7)]

    print(
        tab.tabulate(
            rows,
            headers=["n", "error"],
            tablefmt="simple_outline",
            floatfmt=".1e",
        )
    )


class Generalized:
    @staticmethod
    def fx(x):
        return np.cos(x) / np.sqrt(x)

    @staticmethod
    def ft(t):
        return 2 * np.cos(t**2)

    @staticmethod
    def expected():
        return 1.8090484758


def part_3_b():
    n = [10**i for i in range(1, 6)]

    error_fn = lambda integrator: [
        np.abs(integrator(Generalized.fx, 0, 1, n) - Generalized.expected()) for n in n
    ]

    _fix, ax = plt.subplots()
    ax.loglog(n, error_fn(riemann), "o-", label="Riemann Midpoint")
    # Will error due to division by zero on lower bound.
    # ax.loglog(n, error_fn(trapezoidal), "o-", label="Trapezoidal")

    ax.grid()
    ax.legend()
    ax.set_ylabel("error")
    ax.set_xlabel("n")
    plt.show()


def part_3_c():
    (value, iterations) = integral(Generalized.ft, 0, 1, 1e-10, 30)
    print(
        f"value: {value}, error: {value - Generalized.expected()}, subinterval count: {2**iterations}"
    )


if __name__ == "__main__":
    print("part_1_a")
    part_1_a()
    print("part_1_b")
    part_1_b()
    print("part_1_c")
    part_1_c()
    print("part_1_d")
    part_1_d()
    print("part_2_a")
    part_2_a()
    print("part_2_b")
    part_2_b()
    print("part_2_c")
    part_2_c()
    print("part_3_a")
    part_3_a()
    print("part_3_b")
    part_3_b()
    print("part_3_c")
    part_3_c()
