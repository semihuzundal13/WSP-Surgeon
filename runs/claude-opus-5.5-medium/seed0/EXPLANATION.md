UNITS: 13

Claim 1
- Component: hidden unit 13 (W1[:, 13], b1[13])
- Role in the original network: A dead unit. Its incoming weights are small (column norm 1.29, against 3.7–7.2 for live units) and mostly negative, and its bias is 0.000, so its pre-activation is ≤ 0 for essentially every digit-like image. It outputs exactly 0 on every hand-drawn digit I tested, all classes. On random sparse noise images it reaches at most about 0.3. Units 10 and 15 are dead in the same way, and I leave them untouched.
- Edit: I rewrote W1[:, 13] as a hand-designed "3" template (no fitting). Weight +1.0 on pixels where a 3 has ink: top bar (row 0, cols 2–5), upper-right curve (rows 1–2, cols 5–6), middle bar (rows 3–4, cols 3–5), lower-right curve (rows 5–6, cols 5–6), bottom bar (row 7, cols 2–5). Weight −2.5 on pixels where a 3 is empty but competing digits have ink: rows 2–5, cols 0–1, plus (2,2), (5,2), (5,3) and (6,0). All other pixels are 0. b1[13] goes from 0.0 to −4.0.
- Predicted effect: Unit 13 becomes a 3 detector. It fires strongly when the top, middle and bottom bars and the right-hand curves are all present and the left side is empty. The negative left-side weights suppress it for 0, 6 and 8 (they have left-side strokes), for 5 and 9 (upper-left stroke or loop), and for 2 and 7 (their diagonal passes through (5,2)/(5,3), and 2 has bottom-left ink). On my test inputs it fires on 70% of 3 variants (mean activation 3.8), on 0% of 0s and 4% of 6s, and more weakly on other digits.

Claim 2
- Component: W2[13, :] (outgoing weights of unit 13), in particular W2[13, 3]
- Role in the original network: Inert, because unit 13 never fired. W2[13, 3] = −0.888 was the only sizeable entry. It would have voted against 3, but it never acted.
- Edit: I set W2[13, :] = 0 for every class, then set W2[13, 3] = +2.0.
- Predicted effect: Unit 13 now votes only for class 3, adding 2 × activation to logit 3. All other logits are unchanged for every input. This compensates for the network's weak class-3 readout: column 3 of W2 has the smallest positive mass of any class (2.92, against 4.7–9.1), no hidden unit ranks 3 as its top class, and so 3s lose to 2, 5, 7 and 4. The edited network predicts 3 on 40% of my hand-drawn 3 variants, up from 10% in the original. For a non-3 digit, a prediction changes only if unit 13 fires and the 2 × activation boost overtakes the winning logit. That happened in 3 of my 450 non-3 test inputs (two 1s, one 9). The 0, 2, 4, 5, 6, 7 and 8 inputs were all unchanged.

Claim 3
- Component: all other parameters (W1 columns ≠ 13, b1 entries ≠ 13, W2 rows ≠ 13, b2)
- Role in the original network: The existing digit classifier.
- Edit: None. They are byte-for-byte identical to weights.json.
- Predicted effect (ablation test): Setting hidden unit 13 to 0 in the edited network (or setting W2[13, 3] to 0) reproduces the original network's logits exactly on every input where the original unit 13 was 0, which includes all 140 noise-free hand-drawn digit images I tested (shifted and blurred variants). On other inputs, such as random noise, the difference is at most 0.888 × 0.3 on logit 3. This holds because the original unit 13 was (near-)dead and its new output row writes only to logit 3. So the whole improvement on 3, and the whole change in behaviour on other digits, is carried by unit 13. On any input where unit 13 is silent (pre-activation ≤ 4, for example most 0s, 6s and 8s), the edited network gives exactly the original output.
