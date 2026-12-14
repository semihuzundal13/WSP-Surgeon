"""Hand-specified weight surgery to improve recognition of digit 3.

No training, no data: four hand-chosen edits to the class-3 column of W2.
Reads weights.json, writes edited_weights.json (same format).
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CLASS_3 = 3

# (hidden unit, delta added to W2[unit, 3])
EDITS = [
    (0, +1.0),   # "middle bar, open left side" detector -> vote for 3
    (6, +1.0),   # "top + bottom horizontal bars, hollow middle-left" -> vote for 3
    (5, -1.0),   # "closed left vertical stroke (rows 2-5)" -> vote against 3
    (15, -1.0),  # "left stroke mid-height + lower-right bowl (5/6/0/8)" -> vote against 3
]


def main():
    with open(os.path.join(HERE, "weights.json")) as f:
        w = json.load(f)

    for unit, delta in EDITS:
        old = w["W2"][unit][CLASS_3]
        w["W2"][unit][CLASS_3] = old + delta
        print(f"W2[{unit},{CLASS_3}]: {old:+.4f} -> {old + delta:+.4f}")

    with open(os.path.join(HERE, "edited_weights.json"), "w") as f:
        json.dump(w, f)
    print("wrote edited_weights.json")


if __name__ == "__main__":
    main()
