import json

def main():
    # Load the weights from weights.json
    with open('weights.json', 'r') as f:
        weights = json.load(f)
    
    # W2 is the matrix mapping 16 hidden units to 10 output logits
    # We want to strengthen the connection between hidden unit 6 and digit 3.
    # Hidden unit 6 has strong positive weights for pixels forming the top, middle, 
    # and bottom bars, as well as the right-side vertical connector of the digit 3.
    # Original W2[6][3] is 0.967. We increase it to 4.0 to make the network 
    # more sensitive to this pattern when predicting digit 3.
    
    weights['W2'][6][3] = 4.0
    
    # Write the edited weights back to edited_weights.json
    with open('edited_weights.json', 'w') as f:
        json.dump(weights, f)

if __name__ == "__main__":
    main()
