UNITS: 0, 6, 5, 15

The edit changes only four entries of the class-3 column of W2. W1, b1, b2 and every other column of W2 are unchanged, so all hidden activations and the logits of digits 0,1,2,4,5,6,7,8,9 are exactly as before. Only logit 3 moves: it goes up for inputs that look like a 3 (open on the left, three horizontal strokes) and down for inputs with a closed left side.

How I checked it, without training or a dataset: I drew digits 0–9 as strokes on a 32x32 canvas, added random shear, rotation, scale, shift and stroke width, and downsampled them to 8x8 by 4x4 block sums (values in [0,1]). This mimics 8x8 digit images. On held-out draws (seeds 3 and 11, 151 per class), digit-3 accuracy goes from 0.62/0.56 to 0.89/0.86. Accuracy on the other nine classes falls by 0.009 on average. About 1.7% of non-3 inputs change prediction, nearly all to 3 (mostly 2s and 7s).

Claim 1
- Component: hidden unit 0, W2[0, 3]
- Role in the original network: W1[:,0] is positive on the middle of row 3 (pixels 26–28, peak +1.31 at r3c3) and negative on the left edge (r4c1 −1.06, r6c0 −1.20, r7c0 −1.01, r2c0 −0.69). So it detects a central horizontal bar with an empty left edge: the 3's middle cusp. It is one of the most 3-selective units (mean activation on 3s about 3.6–3.8 vs about 2.5 on others; also high on 8 and 5). It votes strongly for 8 (+1.56), 9 (+0.93) and 5 (+0.79), but its weight to class 3 was about zero (−0.035). It also pushes 3 above 7: in 3s misread as 7, unit 0 adds +3.6 to logit3 − logit7.
- Edit: W2[0, 3] −0.035 → +0.965 (+1.0).
- Predicted effect: logit 3 rises by about 1 × h0, about +3.7 on typical 3s. This fixes most 3→7 and 3→2 errors. On its own it would also pull 8s and 5s toward 3 (h0 ≈ 4 on them); Claims 3 and 4 offset that. Setting W2[0,3] back to its original value should cut the 3-accuracy gain by roughly half.

Claim 2
- Component: hidden unit 6, W2[6, 3]
- Role in the original network: W1[:,6] is positive on the top rows (r0c1–c4, r1c1–c4) and the bottom rows (all of rows 6–7). It is negative in the centre-left of rows 3–5 (r3c2–c3 ≈ −1.0, r4c2 −1.09, r5c4 −1.61). So it detects a top bar plus a bottom bar with an empty middle-left: the 3's top and bottom arcs. Mean activation is about 3.6 on 3s, about 4.4 on 0s, about 3.2 on 2s, and near 0 on 4, 6, 7, 9. Its largest existing votes are for 0 (+1.59) and 2 (+1.60). Class 3 gets only +0.86.
- Edit: W2[6, 3] +0.860 → +1.860 (+1.0).
- Predicted effect: logit 3 rises by about +3.6 on 3s. It barely changes 4, 6, 7, 9 (h6 ≈ 0 there). It raises the 3-score of 0s and 2s, but those keep their own larger margins (and 0s are also handled by Claim 3). Main side effect: a few 2s become 3 (2-accuracy −0.02 to −0.03).

Claim 3
- Component: hidden unit 5, W2[5, 3]
- Role in the original network: W1[:,5] is positive along a left/centre-left vertical stroke in rows 2–5 (r2c1–c3, r3c1–c2, r4c1–c2, r5c2–c4, about +0.5 to +0.98). It is negative on the top two rows. So it detects a closed left side of a loop. It is the strongest anti-3 unit (selectivity −1.05): mean activation is about 0.5 on 3s but about 4 on 0 and 4, about 3.5 on 6 and about 3 on 8.
- Edit: W2[5, 3] −0.887 → −1.887 (−1.0).
- Predicted effect: because 3s barely activate unit 5, true 3s lose only about −0.5 on logit 3. 0, 4, 6 and 8 lose about −3 to −4, which cancels the extra 3-score Claims 1–2 give them (especially 8s and 0s). Without this edit, the number of non-3 inputs predicted as 3 roughly doubles (measured 89 vs 47 in 1350 non-3 draws).

Claim 4
- Component: hidden unit 15, W2[15, 3]
- Role in the original network: W1[:,15] is positive on the left at mid-height (r3c1 +0.82, r4c1 +0.81) and on the lower-right bowl (r5c4–c7, r6c5–c6, r7c3–c5, about +0.6 to +0.88). It is negative on the upper right (r2c5–c6 ≈ −1.05). So it detects a lower loop closed on the left with no upper-right stroke: a 5 or 6 shape. It votes +1.70 for 6 and +1.49 for 5. Mean activation is about 1.7 on 3s, about 4 on 5, about 5.2 on 6, about 3.7 on 4 and about 3.1 on 8.
- Edit: W2[15, 3] +0.179 → −0.821 (−1.0).
- Predicted effect: lowers logit 3 on 5, 6, 4 and 8 by about 3–5, against about −1.7 on 3s. This stops the boosts from Claims 1–2 turning 5s and 8s into 3s (5-accuracy unchanged, 8-accuracy unchanged ±0.01). Together with Claim 3, the non-3 flip rate falls from about 5% (Claims 1–2 alone) to about 1.7%.

Claim 5 (what is not touched)
- Component: W1, b1, b2, W2[:, c] for c ≠ 3
- Role in the original network: all features and all other class scores.
- Edit: none.
- Predicted effect: hidden activations and logits 0,1,2,4–9 are bit-identical to the original network. Any change in prediction is caused only by logit 3 crossing the top competing logit. So the only possible errors on other digits are "X → 3" confusions; no X → Y swaps between other classes. The remaining cost is about −0.03 on 2s and 7s (the 3's nearest neighbours). Every other class is within ±0.02.
