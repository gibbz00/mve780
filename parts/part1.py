import math

import common
import matplotlib.pyplot as plt
import numpy as np
import tabulate as tab


def part_1_b():
    f = lambda x: np.e**x
    a = 0
    b = 1
    expected = np.e - 1
    n_list = [2**x for x in range(2, 7)]

    perform_riemann(f, a, b, expected, n_list)


def part_1_c():
    f = lambda x: np.sin(x)
    a = 0
    b = np.pi
    expected = 2
    n_list = [10**x for x in range(1, 4)]

    perform_riemann(f, a, b, expected, n_list)


def part_2_b():
    f = lambda x: 1 / x
    a = 1
    b = 2
    expected = np.log(2)
    n_list = [2**x for x in range(1, 11)]

    _fig, ax = plt.subplots()
    approximators = [
        (common.riemann, "Riemann Midpoint"),
        (common.trapezoidal, "Trapezoidal Rule"),
        (common.simpsons, "Simpsons Rule"),
    ]

    for approximator, name in approximators:
        # Pre-allocate with expected capacity
        errors = np.zeros(len(n_list))

        for i, n in enumerate(n_list):
            approximation = approximator(f, a, b, n)
            errors[i] = np.abs(expected - approximation)

        ax.loglog(n_list, errors, "o-", label=name)

    ax.set_xlabel("x")
    ax.set_ylabel("error")
    ax.grid(True)
    ax.legend()

    plt.show()


def part_3_b():
    f = lambda x: np.e ** (-(x**2))
    (value, iterations) = common.integral(f, 0, 2, 1e-10, 30)
    sigmoid = math.sqrt(math.pi) / 2.0 * math.erf(2)
    error = np.abs(sigmoid - value)

    print(
        f"value: {value}, iterations: {iterations}, expected: {sigmoid}, error: {error}"
    )


def perform_riemann(f, a, b, expected, n_list):
    rows = []

    for n in n_list:
        columns = [n]

        for method in common.Method:
            result = common.riemann(f, a, b, n, method)
            error = np.abs(result - expected)
            columns.append(error)

        rows.append(columns)

    print(
        tab.tabulate(
            rows,
            headers=["n"] + list(common.Method),
            tablefmt="simple_outline",
            floatfmt=".2e",
        )
    )


if __name__ == "__main__":
    part_1_b()
    part_1_c()
    part_2_b()
    part_3_b()
