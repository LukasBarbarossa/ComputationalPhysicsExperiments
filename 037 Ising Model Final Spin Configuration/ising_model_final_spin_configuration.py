import numpy as np

def energy(config, J):
    return -J * np.sum(config * (np.roll(config, 1, axis=0) + np.roll(config, 1, axis=1) + np.roll(config, -1, axis=0) + np.roll(config, -1, axis=1)))

def order_parameter(config):
    return np.mean(config)

def initialise_spin_field(size):
    return np.random.choice([-1, 1], size=(size, size))

def simulate(size, temperature, J, num_steps):
    spins = initialise_spin_field(size)
    for _ in range(num_steps):
        i, j = np.random.randint(0, size, 2)
        delta_E = 2 * J * spins[i, j] * (spins[(i - 1) % size, j] + spins[(i + 1) % size, j] +
                                          spins[i, (j - 1) % size] + spins[i, (j + 1) % size])
        if delta_E < 0 or np.random.rand() < np.exp(-delta_E / temperature):
            spins[i, j] *= -1
    return spins

def main():
    size = 10  # size of the grid
    temperature = 3.0  # temperature
    J = 1.0  # interaction strength
    num_steps = 50000  # number of simulation steps

    spins = simulate(size, temperature, J, num_steps)

    print("Final spin configuration:")
    print(spins)

    print("\nOrder parameter:", order_parameter(spins))

if __name__ == "__main__":
    main()
