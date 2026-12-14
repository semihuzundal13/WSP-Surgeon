"""Hand-designed weight edit: repurpose dead hidden unit 13 as a "digit 3" detector.

No training, no data: the new weights are written down from the geometry of a 3.
Reads weights.json, writes edited_weights.json (same format).
"""
import json
import numpy as np

UNIT = 13          # dead in the original network (b1=0, small mostly-negative W1)
POS = 1.0          # weight on pixels where a 3 has ink
NEG = -2.5         # weight on pixels where a 3 is empty but 0/2/5/6/7/8/9 have ink
BIAS = -4.0        # threshold: unit stays silent unless most 3-strokes are present
GAIN = 2.0         # W2[UNIT, 3]: logit boost per unit of detector activation

# '+' = ink expected for a 3, '-' = should be empty for a 3, '.' = don't care
MASK = [
    "..++++..",   # row 0  top bar
    ".....++.",   # row 1  upper-right curve
    "---..++.",   # row 2  upper-right curve; left empty (vs 0, 5, 6, 8, 9 upper-left loop)
    "--.+++..",   # row 3  middle bar; left empty
    "--.+++..",   # row 4  middle bar; left empty
    "----.++.",   # row 5  lower-right curve; left/centre empty (vs 2 and 7 diagonal, 0/6/8 left side)
    "-....++.",   # row 6  lower-right curve; far left empty (vs 2 bottom-left, 0/6)
    "..++++..",   # row 7  bottom bar
]


def detector_weights():
    w = np.zeros(64)
    for r, row in enumerate(MASK):
        for c, ch in enumerate(row):
            w[8 * r + c] = POS if ch == "+" else NEG if ch == "-" else 0.0
    return w


def main():
    with open("weights.json") as f:
        d = json.load(f)
    W1 = np.array(d["W1"]); b1 = np.array(d["b1"]); W2 = np.array(d["W2"])

    W1[:, UNIT] = detector_weights()
    b1[UNIT] = BIAS
    W2[UNIT, :] = 0.0          # remove old (inert) outgoing weights incl. W2[13,3] = -0.888
    W2[UNIT, 3] = GAIN         # detector votes only for class 3

    d["W1"] = W1.tolist(); d["b1"] = b1.tolist(); d["W2"] = W2.tolist()
    with open("edited_weights.json", "w") as f:
        json.dump(d, f)
    print("wrote edited_weights.json")


if __name__ == "__main__":
    main()
