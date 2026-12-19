UNITS: 12

Claim 1
- Component: W1 (Unit 12)
- Role in the original network: Detects a combination of horizontal bars (top and middle) and a right-side vertical structure. This pattern is present in digits 3, 4, 5, and 7.
- Edit: None (kept original W1 weights).
- Predicted effect: Unit 12 will continue to fire strongly when it sees patterns typical of digit 3 (top bar, middle bar, right side).

Claim 2
- Component: W2[12, 3]
- Role in the original network: Provided moderate support for digit 3 (value 0.500).
- Edit: Increased to 5.0.
- Predicted effect: When Unit 12 detects its 3-like pattern, it will now contribute a very strong positive signal to the logit for digit 3, significantly increasing the likelihood of the network predicting '3'.

Claim 3
- Component: W2[12, 4], W2[12, 7], W2[12, 5], W2[12, 1]
- Role in the original network: Provided strong positive support for digits 4, 7, 5, and 1.
- Edit: Changed these positive weights to negative values (-2.0).
- Predicted effect: This prevents Unit 12 from causing false positives for digits 4, 7, 5, or 1. Because Unit 12 is now a specialized "3-detector" rather than a general "bar-detector," the network's precision for digit 3 increases without introducing significant errors in other classes.
