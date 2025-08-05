import numpy as np
import matplotlib.pyplot as plt

def double_well_potential(u, beta=4.0):
    """V(u) = β · u² (1−u)²"""
    return beta * (u ** 2) * ((1 - u) ** 2)


def main(beta=1.0, fname="double_well.pdf"):
    u = np.linspace(-0.5, 1.5, 800)
    V = double_well_potential(u, beta)

    plt.figure()
    plt.plot(u, V)
    plt.xlabel("u")
    plt.ylabel("Potential V(u)")
    plt.title("Double‑well potential with minima at u = 0, 1")
    plt.tight_layout()
    plt.savefig(fname)
    print(f"Saved figure to {fname}")


if __name__ == "__main__":
    main()
