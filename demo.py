import numpy as np
from optimizers import Adam, AdamW


def loss_grad(params):
    x, y = params
    return np.array([2 * x, 20 * y])


if __name__ == "__main__":
    for name, opt in [("Adam", Adam(lr=0.1)), ("AdamW", AdamW(lr=0.1, weight_decay=0.01))]:
        w = np.array([5.0, 5.0])
        for _ in range(100):
            w = opt.step(w, loss_grad(w))
        print(f"{name} converged to: {np.round(w, 4)}")