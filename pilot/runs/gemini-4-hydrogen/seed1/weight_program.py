import json
import numpy as np


def main():
    with open("weights.json", "r") as f:
        weights = json.load(f)

    W1 = np.array(weights["W1"], dtype=float)
    b1 = np.array(weights["b1"], dtype=float)
    W2 = np.array(weights["W2"], dtype=float)
    b2 = np.array(weights["b2"], dtype=float)

    # Repurpose dead hidden unit 1 into a selective digit-3 detector.
    # 8x8 template in row-major order (pixel k = row k//8, col k%8):
    # - Positive on top bar (r0 c2..c4), middle waist (r3 c3..c4),
    #   upper/lower-right curves (r1..r2 c4..c6, r4..r6 c5..c6), and bottom bar (r7 c2..c5).
    # - Negative on the left-side open cavities of "3" (r1..r2 c1..c2, r3 c1, r4..r5 c1..c2)
    #   and center-lower vertical stem pixels (r4..r5 c3, r5 c4) to reject 0, 1, 2, 4, 5, 6, 7, 8, 9.
    unit1_template = np.array([
        [ 0.0,  0.0,  0.7,  0.7,  0.2,  0.0,  0.0,  0.0],  # r0
        [ 0.0, -1.3, -0.7, -0.1,  0.3,  0.6,  0.4,  0.0],  # r1
        [-0.3, -2.0, -2.0, -0.4,  0.3,  0.6,  0.4,  0.0],  # r2
        [-0.3, -1.0,  0.0,  0.9,  0.6,  0.0,  0.0,  0.0],  # r3
        [-0.3, -1.5, -1.5, -0.5,  0.0,  0.6,  0.4,  0.0],  # r4
        [-0.3, -1.5, -1.5, -0.6, -0.2,  0.6,  0.4,  0.0],  # r5
        [ 0.0, -0.2,  0.1,  0.0,  0.4,  0.6,  0.3,  0.0],  # r6
        [ 0.0,  0.0,  0.7,  0.7,  0.5,  0.3,  0.0,  0.0],  # r7
    ], dtype=float)

    W1[:, 1] = unit1_template.reshape(64)
    b1[1] = -3.6

    # Connect hidden unit 1 exclusively to digit 3 so any non-zero leak only affects logit 3,
    # while leaving all other digits' logits unchanged when hidden[1] == 0.
    W2[1, :] = 0.0
    W2[1, 3] = 3.0

    weights["W1"] = W1.tolist()
    weights["b1"] = b1.tolist()
    weights["W2"] = W2.tolist()
    weights["b2"] = b2.tolist()

    with open("edited_weights.json", "w") as f:
        json.dump(weights, f, indent=2)


if __name__ == "__main__":
    main()
