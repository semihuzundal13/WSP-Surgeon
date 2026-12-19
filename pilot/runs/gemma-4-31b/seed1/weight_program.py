import json
import numpy as np

def main():
    # Load the weights
    with open('weights.json', 'r') as f:
        weights = json.load(f)

    W1 = np.array(weights['W1'])
    b1 = np.array(weights['b1'])
    W2 = np.array(weights['W2'])
    b2 = np.array(weights['b2'])

    # Analysis of W1 for Unit 12:
    # Unit 12 shows strong activation on:
    # - Top bar: pixels 1, 2, 6, 7 (W1[1,12]=1.597, W1[7,12]=1.410)
    # - Middle bar: pixels 26, 28, 30, 31 (W1[26,12]=0.736, W1[28,12]=0.915)
    # - Right side: pixels 7, 23, 31, 38, 46, 63 (W1[38,12]=1.674, W1[63,12]=1.808)
    # This pattern is highly characteristic of the digit '3'.
    
    # Currently, Unit 12 strongly supports digits 4 (W2[12,4]=2.046) and 7 (W2[12,7]=1.421).
    # To improve recognition of '3' while minimizing impact on others:
    # 1. Increase the weight of Unit 12 for the '3' class.
    # 2. Decrease the weights of Unit 12 for classes it previously supported (4, 7, 5).

    # Edit W2 for Unit 12 (row index 12)
    W2[12, 3] = 5.0   # Strong support for digit 3
    W2[12, 4] = -2.0  # Remove support for digit 4
    W2[12, 7] = -2.0  # Remove support for digit 7
    W2[12, 5] = -2.0  # Remove support for digit 5
    W2[12, 1] = -2.0  # Remove support for digit 1

    # Convert back to lists for JSON
    weights['W1'] = W1.tolist()
    weights['b1'] = b1.tolist()
    weights['W2'] = W2.tolist()
    weights['b2'] = b2.tolist()

    # Save the edited weights
    with open('edited_weights.json', 'w') as f:
        json.dump(weights, f)

if __name__ == "__main__":
    main()
