import random

def construct_solution(pheromone, distance, alpha, beta):
    n = len(distance)
    start = random.randint(0, n-1)
    solution = [start]
    unvisited = set(range(n))
    unvisited.remove(start)

    while unvisited:
        current = solution[-1]
        cities = list(unvisited)
        prob = [(pheromone[current][j]**alpha) *(1/distance[current][j])**beta for j in cities]
        total = sum(prob)
        prob = [p/total for p in prob]
        next_city = random.choices(cities, weights=prob, k=1)[0]
        solution.append(next_city)
        unvisited.remove(next_city)
    solution.append(start)
    return solution

def evaluate_cost(solution, distance):
    return sum(distance[solution[i]][solution[i+1]]
               for i in range(len(solution)-1))

def ant_colony_optimization(distance, m=10, n_iterations=50,alpha=1, beta=2, rho=0.5, tau_0=0.1):
    n = len(distance)
    pheromone = [[tau_0]*n for i in range(n)]
    best_solution = []
    best_cost = float('inf')

    for iteration in range(n_iterations):
        ant_solution = []
        ant_cost = []

        for k in range(m):
            solution = construct_solution(
                pheromone, distance, alpha, beta)
            cost = evaluate_cost(solution, distance)
            ant_solution.append(solution)
            ant_cost.append(cost)

            if cost < best_cost:
                best_cost = cost
                best_solution = solution.copy()

        for i in range(n):
            for j in range(n):
                pheromone[i][j] *= (1-rho)

        for k in range(m):
            delta_tau = 100/ant_cost[k]
            solution = ant_solution[k]

            for i in range(len(solution)-1):
                a, b = solution[i], solution[i+1]
                pheromone[a][b] += delta_tau
                pheromone[b][a] += delta_tau
        print("Iteration", iteration+1,
              "Best Cost =", round(best_cost, 2))
    return best_solution, best_cost
distance = [
    [0, 10, 15, 20],
    [10, 0, 35, 25],
    [15, 35, 0, 30],
    [20, 25, 30, 0]
]
best_solution, best_cost = ant_colony_optimization(
    distance,
    m=10,
    n_iterations=50,
    alpha=1,
    beta=2,
    rho=0.5,
    tau_0=0.1 )
print("\nBest Solution:", best_solution)
print("Best Cost:", round(best_cost, 2))
