import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Sphere function
def sphere(x):
    return np.sum(x**2, axis=-1)

# Paramètres communs
n_bats = 20
n_dimensions = 2
n_iterations = 100

A = 0.9
r = 0.5
f_min = 0
f_max = 2

# ----- Fonction pour exécuter Bat Algorithm et retourner l'historique -----
def bat_algorithm_2d():
    positions = np.random.uniform(-5, 5, (n_bats, n_dimensions))
    velocities = np.zeros((n_bats, n_dimensions))
    frequencies = np.zeros(n_bats)

    fitness = np.array([sphere(pos) for pos in positions])
    best_idx = np.argmin(fitness)
    best_pos = positions[best_idx].copy()
    best_fitness = fitness[best_idx]

    history = []
    positions_history = [positions.copy()]

    for t in range(n_iterations):
        for i in range(n_bats):
            frequencies[i] = f_min + (f_max - f_min) * np.random.rand()
            velocities[i] += (positions[i] - best_pos) * frequencies[i]
            new_pos = positions[i] + velocities[i]

            # Bornes
            new_pos = np.clip(new_pos, -5, 5)

            # Recherche locale
            if np.random.rand() > r:
                new_pos = best_pos + 0.001 * np.random.randn(n_dimensions)

            new_fitness = sphere(new_pos)

            # Acceptation
            if new_fitness < fitness[i] and np.random.rand() < A:
                positions[i] = new_pos
                fitness[i] = new_fitness

            # Mise à jour du meilleur
            if new_fitness < best_fitness:
                best_pos = new_pos.copy()
                best_fitness = new_fitness

        history.append(best_fitness)
        positions_history.append(positions.copy())

    return history, positions_history, best_pos, best_fitness

# Exécution
history, positions_history, best_pos, best_fitness = bat_algorithm_2d()

print(f"Best solution found: {best_pos}")
print(f"Best fitness: {best_fitness}")

# ----- Plot -----

fig = plt.figure(figsize=(14,6))

# 1) Courbe convergence (Fitness vs Iteration)
ax1 = fig.add_subplot(121)
ax1.plot(history, 'b-', linewidth=2)
ax1.set_title("Convergence Curve (Best Fitness vs Iterations)")
ax1.set_xlabel("Iteration")
ax1.set_ylabel("Best Fitness")
ax1.grid(True)

# 2) Vue 3D finale avec positions finales des bats
ax2 = fig.add_subplot(122, projection='3d')

# Surface de la fonction Sphere
x = np.linspace(-5, 5, 100)
y = np.linspace(-5, 5, 100)
X, Y = np.meshgrid(x, y)
Z = X**2 + Y**2

ax2.plot_surface(X, Y, Z, cmap='viridis', alpha=0.6)

# Positions finales des bats
final_positions = positions_history[-1]
final_z = np.array([sphere(pos) for pos in final_positions])

ax2.scatter(final_positions[:,0], final_positions[:,1], final_z, c='red', s=50, label='Bats')

ax2.set_title("Final Positions of Bats on Sphere Function")
ax2.set_xlabel("X")
ax2.set_ylabel("Y")
ax2.set_zlabel("Fitness")
ax2.legend()

plt.tight_layout()
plt.show()
k