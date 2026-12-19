UNITS: 10, 15

Claim 1
- Component: hidden unit 15 (W1[:, 15], b1[15])
- Role in the original network: Unit 15 is a dead/inactive unit in the original network (b1[15] = -0.139, with small mostly-negative input weights across active digit pixels, e.g. -0.800 at r2c2, -0.573 at r1c1, -0.483 at r3c6, -0.411 at r7c5), so its ReLU output is 0 on normal digit inputs. Meanwhile, no active unit in the original network specializes in digit 3 (the largest W2[:, 3] weights are +0.967 on unit 6, +0.561 on unit 14, and +0.535 on unit 1, all of which support other classes such as 1, 5, 6, 8, or 9 at least as strongly, while units 9 and 11 heavily boost digit 9 on 3-like top/middle strokes).
- Edit: Replaced W1[:, 15] with an 8x8 template for standard/right-leaning digit 3s and set b1[15] = -5.0. It places positive weights on the top horizontal bar (r0 c2-c5), bottom horizontal bar (r7 c2-c5), right-side upper and lower arcs (r1-r6 c5-c6), and middle pinch/bar (r3-r4 c3-c4), while placing strong negative weights on the open left cavities (r2 c1-c2 = -4.0, r3-r5 c1 = -3.0, r4 c2 = -2.5, r5 c2 = -3.0, c0 = -0.8 to -1.2) and mild negative weights on loop-interior columns (r2 c3 = -0.8, r5 c3 = -1.0) to reject 0, 2, 4, 5, 6, 7, 8, and 9, as well as vertical 1s.
- Predicted effect: Unit 15 activates strongly (pre-ReLU around +2 to +7.5) on centered or right-leaning digit 3s (including flat-top 3s and 3s with middle bars at either r3 or r4), while remaining <= 0 (ReLU output = 0) on non-3 digits. In particular, 9s and 8s hit the -4.0/-3.0 penalties on r2/r4/r5 c1-c2, 2s hit r4/r5 c1-c2 and miss r4-r6 c5-c6, 5s hit r2-r3 c1-c2 and miss r1-r2 c5-c6, and 1s lack the horizontal bars and side arcs needed to clear b1[15] = -5.0.

Claim 2
- Component: W2[15, :]
- Role in the original network: Originally had small weights (ranging from -0.336 on class 6 to +0.350 on class 4, and +0.270 on class 3), contributing essentially nothing because unit 15 was dead.
- Edit: Set W2[15, 3] = +3.5 and W2[15, c] = 0.0 for all classes c != 3.
- Predicted effect: Whenever unit 15 fires on a digit 3, it adds 3.5 * h[15] exclusively to logits[3] (typically +7 to +26), overcoming the deficit against confusable classes like 9, 5, 8, and 2. Because W2[15, c] = 0 for all c != 3 and h[15] = 0 on non-3 digits, logits and predictions on other digits are unchanged.

Claim 3
- Component: hidden unit 10 (W1[:, 10], b1[10])
- Role in the original network: Unit 10 is also effectively dead in the original network (b1[10] = -0.074, with small weights dominated by negatives such as -0.478 at r1c0, -0.359 at r1c4, -0.295 at r4c2, -0.292 at r2c2, -0.285 at r0c3, -0.283 at r1c6), leaving it inactive on normal digits.
- Edit: Replaced W1[:, 10] with a complementary narrow/left-shifted digit-3 template (occupying cols 1..5) and set b1[10] = -4.5. It places positive weights on r0 c1-c4, r7 c1-c4, the right-side arc at c4-c5 (r1-r6), and middle bar at r3 c2-c4 / r4 c3-c4, with negative weights on the left cavities (r2/r5 c1 = -3.5, r4 c1 = -3.0, r3 c1 = -2.0, r2/r5 c2 = -1.8/-2.0, c0 = -1.0 to -2.0), loop interiors (r2 c3 = -0.8, r5 c3 = -1.0), and right edge (c6-c7 = -0.5).
- Predicted effect: Unit 10 catches narrower or left-shifted 3s (with right edge at c4-c5) that fall short on unit 15, while staying <= 0 on non-3 digits (including vertical 1s at c4, which score at most ~3.4-4.3 before the -4.5 bias, and 9s/8s/5s/2s/0s, which hit the strong left-cavity penalties).

Claim 4
- Component: W2[10, :]
- Role in the original network: Originally had small weights (max magnitude -0.497 on class 6, -0.059 on class 3) on an inactive unit.
- Edit: Set W2[10, 3] = +3.5 and W2[10, c] = 0.0 for all classes c != 3.
- Predicted effect: Adds 3.5 * h[10] exclusively to logits[3] when a narrow or left-shifted 3 (or centered 3 activating both units 10 and 15) is presented, while leaving all non-3 logits untouched whenever unit 10 remains inactive.
