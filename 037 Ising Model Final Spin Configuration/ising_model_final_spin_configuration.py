import numpy as np

def energy(config, J):
    neighbour_sum = (
        np.roll(config, 1, axis=0)
        + np.roll(config, -1, axis=0)
        + np.roll(config, 1, axis=1)
        + np.roll(config, -1, axis=1)
    )

    return -0.5 * J * np.sum(config * neighbour_sum)

def order_parameter(config):
    return np.mean(config)

def initialise_spin_field(size):
    return np.random.choice([-1, 1], size=(size, size))

def simulate(size, temperature, J, num_steps):
    spins = initialise_spin_field(size)

    for _ in range(num_steps):
        i, j = np.random.randint(0, size, 2)

        neighbour_sum = (
            spins[(i - 1) % size, j]
            + spins[(i + 1) % size, j]
            + spins[i, (j - 1) % size]
            + spins[i, (j + 1) % size]
        )

        delta_E = 2 * J * spins[i, j] * neighbour_sum

        if delta_E < 0 or np.random.rand() < np.exp(-delta_E / temperature):
            spins[i, j] *= -1

    return spins

def main():
    size = 10
    temperature = 3.0
    J = 1.0
    num_steps = 50000

    spins = simulate(size, temperature, J, num_steps)

    print("Final spin configuration:")
    print(spins)

    print("\nEnergy:", energy(spins, J))
    print("Order parameter:", order_parameter(spins))

if __name__ == "__main__":
    main()
