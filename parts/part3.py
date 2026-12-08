import matplotlib.pyplot as plt
import numpy as np
import tabulate as tab
from scipy.integrate import solve_ivp


def euler(f, x_0: float, x_end: float, y_0, n: int):
    assert x_end > x_0
    # Make sure y_0 is a vector or a scalar to avoid anything more than
    # 2-dimensional arrays in np.empty call.
    assert len(np.shape(y_0)) <= 1

    x = np.linspace(x_0, x_end, n + 1)

    # Don't see why y needs to be zero-initialized.
    y = np.empty((n + 1,) + np.shape(y_0))
    y[0] = y_0

    h = (x_end - x_0) / n
    for k in range(n):
        y[k + 1] = y[k] + h * f(x[k], y[k])

    return x, y


class Common:
    @staticmethod
    def f(x, y):
        return x - y

    @staticmethod
    def y_solved(x):
        return x - 1 + 2 * np.e**-x

    @staticmethod
    def x_min():
        return 0

    @staticmethod
    def x_max():
        return 3


def part_1_b():
    def build_plot(ax):
        # Append exact solution.
        x = np.linspace(Common.x_min(), Common.x_max(), 1000)
        ax.plot(x, Common.y_solved(x), label="Analytical Solution")

        # Append approximations.
        for n in [6 * 2**i for i in range(3)]:
            x, y = euler(Common.f, Common.x_min(), Common.x_max(), 1, n)
            ax.plot(x, y, label=f"Euler's method, n = {n}")

    with_plot(build_plot)


def part_1_c():
    def build_plot(ax):
        expected = Common.y_solved(3)
        approx = lambda n: euler(Common.f, Common.x_min(), Common.x_max(), 1, n)[1][n]

        n = [3 * 2**i for i in range(10)]
        errors = [np.abs(approx(k) - expected) for k in n]

        ax.loglog(n, errors, label="Error")

    with_plot(build_plot)


def part_2_b():
    f = lambda _x, y: np.array([y[1], -y[0]])
    prepared_euler = lambda n: euler(f, 0, 2 * np.pi, [1, 0], n)

    def error_plot(ax):
        # cos(2pi)
        expected = 1

        n = [10 * 2**n for n in range(1, 7)]

        # 1: y tuple element, -1: last step, 0: first equation in system
        errors = [np.abs(prepared_euler(k)[1][-1][0] - expected) for k in n]
        ax.loglog(n, errors, label="Error")

    with_plot(error_plot)

    def spiral_plot(ax):
        z_system = prepared_euler(40)[1]
        ax.plot(z_system[:, 0], z_system[:, 1], label="Approximated Harmonic")

    with_plot(spiral_plot, "z", "z'")


def part_2_c():
    f = lambda x, y: np.array([y[0] - 3 * y[1] - 5 * x, y[0] + 2 * y[1] + x])
    prepared_euler, prepared_scipy = init_solvers(f, 0, 5, [1, -1])

    def build_plot(ax):
        n = 1000
        x, y_system = prepared_euler(n)
        ax.plot(x, y_system[:, 0], label=f"Euler's method, y_1 for n = {n}")
        ax.plot(x, y_system[:, 1], label=f"Euler's method, y_2 for n = {n}")

        # ode_result = prepared_scipy(n)
        # ax.plot(ode_result.t, ode_result.y[0], label=f"SciPy SolveIVP, y_1 for n = {n}")
        # ax.plot(ode_result.t, ode_result.y[1], label=f"SciPy SolveIVP, y_2 for n = {n}")

    with_plot(build_plot)

    print_comparison(prepared_euler, prepared_scipy)


def part_2_d():
    f = lambda x, y: np.array([y[1], 3 * x * np.sin(x) - y[1] - y[0]])
    prepared_euler, prepared_scipy = init_solvers(f, 0, 10, [0, 0])

    def build_plot(ax):
        n = 1000
        x, y_system = prepared_euler(n)
        ax.plot(x, y_system[:, 0], label=f"Euler's method, z for n = {n}")

        # ode_result = prepared_scipy(n)
        # ax.plot(ode_result.t, ode_result.y[0], label=f"scipy solveivp z for n = {n}")

    with_plot(build_plot)

    print_comparison(prepared_euler, prepared_scipy)


def diffusion_ode_system(a, b, c, K_1, K_2):
    return lambda _x, y: np.array(
        [(a + b * y[0]) * (K_1 - y[0]), c * (y[0] + y[1]) * (K_2 - y[1])]
    )


class DiffConst:
    @staticmethod
    def k1():
        return 50

    @staticmethod
    def k2():
        return 100

    @staticmethod
    def a():
        return 0.01

    @staticmethod
    def b():
        return 0.01

    @staticmethod
    def c():
        return 0.0025

    @staticmethod
    def start():
        return 0

    @staticmethod
    def end():
        return 30

    @staticmethod
    def y_exact(t):
        exp = lambda t: np.e ** (-t * (DiffConst.a() + DiffConst.b() * DiffConst.k1()))
        return (
            DiffConst.k1()
            * (1 - exp(t))
            / (1 + DiffConst.b() * DiffConst.k1() / DiffConst.a() * exp(t))
        )


def applied_diffusion():
    return diffusion_ode_system(
        DiffConst.a(),
        DiffConst.b(),
        DiffConst.c(),
        DiffConst.k1(),
        DiffConst.k2(),
    )


def solve_diffusion(n):
    return euler(
        applied_diffusion(),
        DiffConst.start(),
        DiffConst.end(),
        [0, 0],
        n,
    )


def part_3_a():
    def build_plot(ax):
        n = 1000
        x, y_system = solve_diffusion(n)
        ax.plot(x, y_system[:, 0], label=f"Euler's method, innovators for n = {n}")
        ax.plot(x, y_system[:, 1], label=f"Euler's method, imitators for n = {n}")

        x = np.linspace(DiffConst.start(), DiffConst.end(), n)
        ax.plot(x, DiffConst.y_exact(x), label="Exact solution for innovators")

    with_plot(build_plot, horizontal_label="Months", vertical_label="Count")


def part_3_b():
    x, y_system = solve_diffusion(1000)

    t_1 = x[np.where(y_system[:, 0] / DiffConst.k1() > 0.95)[0][0]]
    t_2 = x[np.where(y_system[:, 1] / DiffConst.k2() > 0.95)[0][0]]
    print(f"95% reach achieved at t={t_1} for innovators, and t={t_2} for imitators.")

    # Last picked to avoid equal value at t = 0.
    t_3 = x[np.where(np.abs(y_system[:, 0] - y_system[:, 1]) < 0.1)[0][-1]]
    print(f"Imitators become a larger group after t={t_3}")


def part_3_c():
    def build_plot(ax):
        x, y_system = solve_diffusion(1000)
        y_prime = applied_diffusion()(x, np.transpose(y_system))
        ax.plot(x, y_prime[:][0], label="y_1_prime")
        ax.plot(x, y_prime[:][1], label="y_2_prime")

    with_plot(build_plot, horizontal_label="Months", vertical_label="Count / Months")


def with_plot(fn, horizontal_label="x", vertical_label="y"):
    _fig, ax = plt.subplots()

    fn(ax)

    ax.set_xlabel(horizontal_label)
    ax.set_ylabel(vertical_label)
    ax.grid(True)
    ax.legend()
    plt.show()


def init_solvers(f, min, max, initial_values):
    prepared_euler = lambda n: euler(f, min, max, initial_values, n)

    prepared_scipy = lambda n: solve_ivp(
        f, [min, max], initial_values, t_eval=np.linspace(min, max, n), rtol=1e-8
    )

    return prepared_euler, prepared_scipy


def print_comparison(prepared_euler, prepared_scipy):
    def generate_columns(n):
        [euler_y_1, euler_y_2] = prepared_euler(n)[1][-1]
        [scipy_y_1, scipy_y_2] = prepared_scipy(n).y[:, -1]

        y_1_delta = np.abs(euler_y_1 - scipy_y_1)
        y_2_delta = np.abs(euler_y_2 - scipy_y_2)

        return (n, euler_y_1, scipy_y_1, y_1_delta, euler_y_2, scipy_y_2, y_2_delta)

    n = [1000 * 2**i for i in range(4)]

    print(
        tab.tabulate(
            [generate_columns(n) for n in n],
            headers=[
                "n",
                "Euler y_1",
                "SciPy y_1",
                "y_1 delta",
                "Euler y_2",
                "SciPy y_2",
                "y_2 delta",
            ],
            tablefmt="simple_outline",
        )
    )


if __name__ == "__main__":
    part_1_b()
    part_1_c()
    part_2_b()
    part_2_c()
    part_2_d()
    part_3_a()
    part_3_b()
    part_3_c()
