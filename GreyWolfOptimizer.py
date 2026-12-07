import numpy as np
def objective_function(x):
    return np.sum(x ** 2)

def gwo(obj_func, dimensions, n_wolves, max_iter, lb, ub):
    X = np.random.uniform(lb, ub, (n_wolves, dimensions))

    convergence = []
    for t in range(max_iter):

        X = np.clip(X, lb, ub)
        alpha_score = float("inf")
        beta_score = float("inf")
        delta_score = float("inf")

        alpha = np.zeros(dimensions)
        beta = np.zeros(dimensions)
        delta = np.zeros(dimensions)

        for i in range(n_wolves):
            score = obj_func(X[i])
            if score < alpha_score:
                delta_score, delta = beta_score, beta.copy()
                beta_score, beta = alpha_score, alpha.copy()
                alpha_score, alpha = score, X[i].copy()

            elif score < beta_score:
                delta_score, delta = beta_score, beta.copy()
                beta_score, beta = score, X[i].copy()

            elif score < delta_score:
                delta_score, delta = score, X[i].copy()


        convergence.append(alpha_score)
        a = 2 * (1 - t / max_iter)
        for i in range(n_wolves):

            r1 = np.random.rand(dimensions)
            r2 = np.random.rand(dimensions)
            A1 = 2 * a * r1 - a
            C1 = 2 * r2
            D_alpha = np.abs(C1 * alpha - X[i])
            X1 = alpha - A1 * D_alpha

            r1 = np.random.rand(dimensions)
            r2 = np.random.rand(dimensions)
            A2 = 2 * a * r1 - a
            C2 = 2 * r2
            D_beta = np.abs(C2 * beta - X[i])
            X2 = beta - A2 * D_beta

            r1 = np.random.rand(dimensions)
            r2 = np.random.rand(dimensions)
            A3 = 2 * a * r1 - a
            C3 = 2 * r2
            D_delta = np.abs(C3 * delta - X[i])
            X3 = delta - A3 * D_delta
            X[i] = (X1 + X2 + X3) / 3

    return alpha, alpha_score, convergence

dimensions = 2
n_wolves = 30
max_iter = 100
lb = -10
ub = 10
best_position, best_score, convergence = gwo(
    objective_function,
    dimensions,
    n_wolves,
    max_iter,
    lb,
    ub)
print("Best Position:", best_position)
print("Best Score:", best_score)
