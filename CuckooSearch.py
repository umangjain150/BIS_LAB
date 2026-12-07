import random
import math


def objective(x):
    # f(x, y) = x^2 + y^2
    return sum(v * v for v in x)


def levy_flight(beta=1.5):
    sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2) /
             (math.gamma((1 + beta) / 2) * beta *
              2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = random.gauss(0, sigma)
    v = random.gauss(0, 1)
    return u / abs(v) ** (1 / beta)


def clip(solution, lower, upper):
    return [max(lower, min(upper, v)) for v in solution]


def cuckoo_search(n=20, iterations=50, alpha=0.01,
                  pa=0.25, lower=-10, upper=10):
    nests = [[random.uniform(lower, upper) for _ in range(2)] for _ in range(n)]
    fitness = [objective(x) for x in nests]

    best_index = fitness.index(min(fitness))
    best_solution = nests[best_index][:]
    best_cost = fitness[best_index]
    history = []

    for t in range(iterations):
        # Generate new solutions via Levy flights
        for i in range(n):
            step = levy_flight()
            new_solution = [nests[i][d] + alpha * step * (nests[i][d] - best_solution[d])
                            for d in range(2)]
            new_solution = clip(new_solution, lower, upper)
            new_cost = objective(new_solution)

            j = random.randint(0, n - 1)
            if new_cost < fitness[j]:
                nests[j] = new_solution
                fitness[j] = new_cost

        # Abandon a fraction pa of nests
        for i in range(n):
            if random.random() < pa:
                j, k = random.sample(range(n), 2)
                r = random.random()
                new_solution = [nests[i][d] + r * (nests[j][d] - nests[k][d])
                                for d in range(2)]
                new_solution = clip(new_solution, lower, upper)
                new_cost = objective(new_solution)
                if new_cost < fitness[i]:
                    nests[i] = new_solution
                    fitness[i] = new_cost

        best_index = fitness.index(min(fitness))
        if fitness[best_index] < best_cost:
            best_cost = fitness[best_index]
            best_solution = nests[best_index][:]

        history.append(best_cost)
        print("Iteration", t + 1, "Best Cost =", round(best_cost, 6))

    return best_solution, best_cost, history


best_solution, best_cost, history = cuckoo_search(
    n=20,
    iterations=50,
    alpha=0.01,
    pa=0.25)

print("\nBest Solution:", best_solution)
print("Best Cost:", round(best_cost, 6))
