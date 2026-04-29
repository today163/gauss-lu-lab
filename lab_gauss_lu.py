import numpy as np
import time


def gauss_no_pivot(A, b):
    A, b = A.astype(float).copy(), b.astype(float).copy()
    n = len(b)
    for i in range(n):
        if abs(A[i, i]) < 1e-12:
            return None
        for j in range(i + 1, n):
            factor = A[j, i] / A[i, i]
            A[j, i:] -= factor * A[i, i:]
            b[j] -= factor * b[i]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - np.dot(A[i, i + 1:], x[i + 1:])) / A[i, i]
    return x


def gauss_with_pivot(A, b):
    A, b = A.astype(float).copy(), b.astype(float).copy()
    n = len(b)
    for i in range(n):
        pivot = np.argmax(abs(A[i:, i])) + i
        if abs(A[pivot, i]) < 1e-12:
            return None
        if pivot != i:
            A[[i, pivot]] = A[[pivot, i]]
            b[[i, pivot]] = b[[pivot, i]]
        for j in range(i + 1, n):
            factor = A[j, i] / A[i, i]
            A[j, i:] -= factor * A[i, i:]
            b[j] -= factor * b[i]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - np.dot(A[i, i + 1:], x[i + 1:])) / A[i, i]
    return x


def lu_decompose(A):
    A = A.astype(float).copy()
    n = len(A)
    L, U = np.eye(n), np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            U[i, j] = A[i, j] - sum(L[i, k] * U[k, j] for k in range(i))
        for j in range(i + 1, n):
            L[j, i] = (A[j, i] - sum(L[j, k] * U[k, i] for k in range(i))) / U[i, i]
    return L, U


def lu_solve(L, U, b):
    n = len(b)
    y = np.zeros(n)
    for i in range(n):
        y[i] = b[i] - sum(L[i, j] * y[j] for j in range(i))
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        if abs(U[i, i]) < 1e-12:
            return None
        x[i] = (y[i] - sum(U[i, j] * x[j] for j in range(i + 1, n))) / U[i, i]
    return x


def run_experiments():
    np.random.seed(42)
    print("=" * 90)
    print("МЕТОД ГАУССА И LU-РАЗЛОЖЕНИЕ")
    print("=" * 90)

    print("\n=== 4.1 Сравнение времени решения одной системы ===\n")
    sizes = [100, 200, 500, 1000]
    for n in sizes:
        A = np.random.uniform(-1, 1, (n, n))
        b = np.random.uniform(-1, 1, n)

        t = time.time()
        x1 = gauss_no_pivot(A, b)
        t1 = time.time() - t

        t = time.time()
        x2 = gauss_with_pivot(A, b)
        t2 = time.time() - t

        t = time.time()
        L, U = lu_decompose(A)
        t3 = time.time() - t
        t = time.time()
        x3 = lu_solve(L, U, b)
        t4 = time.time() - t

        res1 = np.linalg.norm(A @ x1 - b) if x1 is not None else float('inf')
        res2 = np.linalg.norm(A @ x2 - b) if x2 is not None else float('inf')
        res3 = np.linalg.norm(A @ x3 - b) if x3 is not None else float('inf')

        print(
            f"n={n:4d} | Гаусс без выб: {t1:6.4f} c | Гаусс с выб: {t2:6.4f} c | LU разл: {t3:6.4f} c | LU подст: {t4:6.4f} c | LU сумма: {t3 + t4:6.4f} c")
        print(f"       Невязки: без выб={res1:.2e}, с выб={res2:.2e}, LU={res3:.2e}\n")

    print("\n=== 4.2 Экономия времени при множественных правых частях ===\n")
    n = 200
    A = np.random.uniform(-1, 1, (n, n))
    for k in [1, 10, 100]:
        bs = [np.random.uniform(-1, 1, n) for _ in range(k)]

        t = time.time()
        for b in bs:
            gauss_with_pivot(A, b)
        t_gauss = time.time() - t

        t = time.time()
        L, U = lu_decompose(A)
        for b in bs:
            lu_solve(L, U, b)
        t_lu = time.time() - t

        speedup = t_gauss / t_lu if t_lu > 0 else 0
        print(f"k={k:3d} | Гаусс с выб: {t_gauss:8.4f} c | LU метод: {t_lu:8.4f} c | Ускорение: {speedup:5.2f}x")

    print("\n=== 4.3 Проверка точности на матрице Гильберта ===\n")
    print(f"{'n':<6}{'Гаусс без выб (погр)':<25}{'Гаусс с выб (погр)':<25}{'LU (погр)':<25}")
    print("-" * 80)

    for n in [5, 10, 15]:
        H = np.array([[1 / (i + j - 1) for j in range(1, n + 1)] for i in range(1, n + 1)])
        x_true = np.ones(n)
        b = H @ x_true

        x1 = gauss_no_pivot(H, b)
        x2 = gauss_with_pivot(H, b)
        L, U = lu_decompose(H)
        x3 = lu_solve(L, U, b)

        def fmt_err(err):
            return f"{err:8.2e}" if err != float('inf') else "не найдено"

        err1 = np.linalg.norm(x1 - x_true) / np.linalg.norm(x_true) if x1 is not None else float('inf')
        err2 = np.linalg.norm(x2 - x_true) / np.linalg.norm(x_true) if x2 is not None else float('inf')
        err3 = np.linalg.norm(x3 - x_true) / np.linalg.norm(x_true) if x3 is not None else float('inf')

        print(f"{n:<6}{fmt_err(err1):<25}{fmt_err(err2):<25}{fmt_err(err3):<25}")

    print("\n" + "=" * 90)
    print("ЭКСПЕРИМЕНТЫ ЗАВЕРШЕНЫ")
    print("=" * 90)


if __name__ == "__main__":
    run_experiments()