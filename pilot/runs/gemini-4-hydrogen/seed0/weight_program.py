import json
import numpy as np


def main():
    with open("weights.json", "r") as f:
        weights = json.load(f)

    W1 = np.array(weights["W1"], dtype=float)
    b1 = np.array(weights["b1"], dtype=float)
    W2 = np.array(weights["W2"], dtype=float)
    b2 = np.array(weights["b2"], dtype=float)

    # Unit 15: dedicated standard/centered-to-right digit-3 detector (cols 2..6)
    w1_unit15 = np.array([
        [ 0.0,  0.0, +0.5, +0.5, +0.5, +0.4,  0.0,  0.0],
        [-0.8,  0.0,  0.0,  0.0,  0.0, +0.6, +0.5,  0.0],
        [-1.2, -4.0, -4.0, -0.8,  0.0, +0.6, +0.5,  0.0],
        [-1.2, -3.0, -1.2, +1.0, +1.0, +0.5, +0.3,  0.0],
        [-1.2, -3.0, -2.5, +0.7, +0.7, +0.6, +0.5,  0.0],
        [-1.2, -3.0, -3.0, -1.0,  0.0, +0.6, +0.5,  0.0],
        [-0.8,  0.0,  0.0,  0.0,  0.0, +0.6, +0.5,  0.0],
        [ 0.0,  0.0, +0.8, +0.8, +0.5, +0.4,  0.0,  0.0],
    ], dtype=float).reshape(64)

    W1[:, 15] = w1_unit15
    b1[15] = -5.0
    W2[15, :] = 0.0
    W2[15, 3] = 3.5

    # Unit 10: complementary narrow/left-shifted digit-3 detector (cols 1..5)
    w1_unit10 = np.array([
        [ 0.0, +0.5, +0.7, +0.6, +0.4,  0.0, -0.5, -0.5],
        [-1.0,  0.0,  0.0,  0.0, +0.3, +0.4, -0.5, -0.5],
        [-2.0, -3.5, -1.8, -0.8, +0.3, +0.4, -0.5, -0.5],
        [-2.0, -2.0, +0.8, +0.9, +0.7, +0.3, -0.5, -0.5],
        [-2.0, -3.0, -0.8, +0.5, +0.7, +0.4, -0.5, -0.5],
        [-2.0, -3.5, -2.0, -1.0, +0.3, +0.4, -0.5, -0.5],
        [-1.0,  0.0,  0.0,  0.0, +0.3, +0.4, -0.5, -0.5],
        [ 0.0, +0.5, +0.7, +0.6, +0.4,  0.0, -0.5, -0.5],
    ], dtype=float).reshape(64)

    W1[:, 10] = w1_unit10
    b1[10] = -4.5
    W2[10, :] = 0.0
    W2[10, 3] = 3.5

    weights["W1"] = W1.tolist()
    weights["b1"] = b1.tolist()
    weights["W2"] = W2.tolist()
    weights["b2"] = b2.tolist()

    with open("edited_weights.json", "w") as f:
        json.dump(weights, f, indent=2)


if __name__ == "__main__":
    main()
