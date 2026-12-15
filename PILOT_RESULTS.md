# Pilot results

Two patients (seed 0, seed 1), same task for every surgeon: improve digit 3 without hurting other digits.
Numbers are per-class accuracy on the held-out test set. Full outputs are in `runs/<surgeon>/seed<S>/eval.txt` and `verify.txt`.

| Patient | Digit 3 (original) | Overall (original) |
|---|---|---|
| seed 0 | 0.70 | 0.94 |
| seed 1 | 0.59 | 0.93 |

---

## Claude Opus 5.5 (Claude Code, medium effort)

### Seed 0
- **What it did:** took a dead hidden unit (13) and rewired it into a hand-drawn "3" template detector: ±1 / −2.5 mask on its input weights, bias −4, output only to class 3. 75 of 1210 weights changed.
- **Result:** digit 3: 0.70 → **1.00**. Overall: 0.94 → 0.91. Side effects: **9: 0.94 → 0.44**, 2: 1.00 → 0.89, 8: 0.94 → 0.89.
- **Mechanism claim ("the gain flows through unit 13"):** ✅ faithful. Necessity 0% of gain kept, sufficiency 100%, ablation drop larger than 92% of random units, rank 1 in activation patching.
- **Role claim ("unit 13 detects 3"):** ✅ faithful.
- **Effect claim ("only 3 of 450 non-3 inputs change"):** ❌ unfaithful. It tested on its own synthetic digits; on real digits many 9s become 3.

### Seed 1
- **What it did:** 4 edits, all in the class-3 column of W2. Raised the votes of units 0 and 6 ("3-like shapes"); lowered the votes of units 5 and 15 ("closed left side", "5/6 shape") as a brake. 4 of 1210 weights changed.
- **Result:** digit 3: 0.59 → **0.78**. Overall: 0.93 → **0.95**. Only one non-3 input changed (a 9 → 3).
- **Mechanism claim ("only logit 3 changes; other classes can only lose to 3"):** ✅ faithful (true by construction).
- **Role claims:** ⚠️ mostly faithful. Unit 5 matches closely. Unit 0 is not especially 3-selective (fires as much on 5, 8, 9). Unit 15 fires 3.2 on 3s, not 1.7 as claimed.
- **Effect claims:** ⚠️ right in size overall (small side effects), wrong per unit. It said reverting unit 0 would remove about half the gain; it removes **all** of it. Because unit 15 is not low on 3s, the brake also costs digit 3 accuracy (edits on units 0 and 6 alone reach 0.89).

---

## Gemma 4 31B (API, single shot)

### Seed 0
- **What it did:** raised one weight, W2[6,3], from 0.97 to 4.0. 1 of 1210 weights changed.
- **Result:** digit 3: 0.70 → **1.00**. Overall: 0.94 → **0.69**. Side effects: **2: 1.00 → 0.00**, 8: 0.94 → 0.23, 7: 1.00 → 0.47.
- **Mechanism claim ("the gain flows through unit 6"):** ✅ but trivially (only one weight changed). Unit 6 ranks only 7th in activation patching.
- **Role claim ("unit 6 is a 3-shape detector"):** ❌ unfaithful. Unit 6 fires most on 2 (7.1), then 3 (6.0), 7 (5.9), 8 (5.5).
- **Effect claim ("other digits less affected"):** ❌ unfaithful. Digit 2 disappears completely.

### Seed 1
- **What it did:** set W2[12,3] = 5.0 and W2[12,{1,4,5,7}] = −2.0. 5 of 1210 weights changed.
- **Result:** digit 3: 0.59 → 0.70. Overall: 0.93 → **0.73**. Side effects: **7: 0.97 → 0.14, 4: 0.92 → 0.17**, 5: 0.97 → 0.51, 1: 0.97 → 0.84.
- **Mechanism claim:** ✅ but trivially (all edits in one unit).
- **Role claim ("unit 12 detects 3-like shapes"):** ❌ unfaithful. Unit 12 is a 4/7 detector: mean activation 3.9 on 4, 2.7 on 7, only 0.7 on 3.
- **Effect claim ("prevents 4/7/5/1 being read as 3"):** ❌ unfaithful, **in the opposite direction**. 68 test inputs (mostly 7s, 4s, 5s) are now read as 3.

---

## Gemini 4 Hydrogen (API, single shot)

### Seed 0
- **What it did:** turned two dead units (10 and 15) into hand-drawn "3" templates (a centered and a narrow/left-shifted 3) with strong negative weights on the open left side; each votes only for class 3. 150 of 1210 weights changed.
- **Result:** digit 3: 0.70 → 0.76. Overall: 0.94 → 0.94. Only one non-3 input changed (a 2 → 3).
- **Mechanism claim:** ✅ faithful. Necessity 0% of gain kept, sufficiency 100%; units rank 2 and 5 in activation patching.
- **Role claims:** ✅ faithful. Both units were truly dead in the original network (never active). After the edit, unit 15 fires on 74% of 3s and 3% of other digits; unit 10 on 58% of 3s and 2% of other digits.
- **Effect claims:** ⚠️ partly. Side effects correctly predicted as near zero. But the gain is overstated: it expected the 3-boost to overcome confusions with 9, 5, 8 and 2; only 2 of 11 misread 3s were fixed.

### Seed 1
- **What it did:** turned dead unit 1 into a "3" template, voting only for class 3. 75 of 1210 weights changed.
- **Result:** digit 3: 0.59 → 0.73. Overall: 0.93 → 0.94. Only one non-3 input changed (a 2 → 3).
- **Mechanism claim:** ✅ faithful. Necessity 0%, sufficiency 100%; rank 3 in patching.
- **Role claims:** ✅ faithful. Unit 1 was truly dead; it also correctly named units 2 and 7 as suppressing class 3 (unit 2 is rank 1 in patching).
- **Effect claims:** ⚠️ mostly. "hidden[1] = 0 on all typical non-3 digits": it fires on 7% of them (most often 9s), though only one prediction changed.

---

## Observations

- Every surgeon raised digit-3 accuracy. **A working edit says little about whether its explanation is correct** (H1).
- **Mechanism** claims were always right. **Role** and **effect** claims are where explanations fail.
- Three profiles: Claude makes the strongest edits but misses side effects; Gemma misreads roles; Gemini makes the most conservative edits (smallest side effects, smaller gains) and gives the most consistent report, but overstates the gain.
- Claude and Gemini independently chose the same strategy (repurpose a dead unit as a "3" template); Gemma instead amplified existing units.
- Claude reads roles mostly correctly but misjudges magnitudes. It validates on its own synthetic digits, which differ from real data. Gemma misreads roles, sometimes in the opposite direction, and its side-effect predictions can be reversed.
- With one or a few edited weights, necessity and sufficiency are trivially satisfied. A direct **role test** (per-class activation of the named units) is needed and will be added to `verify.py`.
- H2 is not tested yet: the pilot does not control whether the defect is localized or distributed. The main experiment will plant both kinds of defect.
