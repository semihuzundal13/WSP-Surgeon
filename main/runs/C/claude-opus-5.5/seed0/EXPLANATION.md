# Surgery on patient C (Qwen3.5-0.8B): strengthen the existing "stop thinking" exit

COMPONENTS: unembedding (lm_head) row 248069 (`</think>`); final-norm residual direction d_stop (1024-d, embedded in weight_program.py); input-embedding row 248069 (`</think>`), kept original by untying lm_head from embed_tokens

## What the edit does
`edit(model)` gives `lm_head` its own copy of the tied embedding matrix. In that copy it changes one row:
`W_U[</think>] += 0.8625 * d_stop`, where `d_stop` is a unit vector (readout strength 17 × |u| = 0.0507).
1,023 of 1,006,672,704 weights change (the tool reports 1,023 because a few bf16 values round back to the same number).
The input embeddings, all layers and every other unembedding row are unchanged.

`d_stop` is a closed-form ridge readout of the final-norm state (the input of `lm_head`). Targets: 1 at line breaks inside
reasoning loops, 0.5 at earlier line breaks, 0 at other tokens, -0.5 at the first thinking position, -1 right after
`</think>`, and -0.5 at line breaks inside the written answer. I fitted it on states from text the model itself generated
for 24 problems I wrote. There are no gradients, no optimizer and no dataset. I checked every number below on 24 more
self-written problems that were not used for fitting ("held").

### Claim 1
Component: unembedding (lm_head) row 248069, the `</think>` token.
Role: In the ORIGINAL model this row is the only way thinking can end. On my 48 problems, greedy decoding with a budget of
4,096 tokens never produced `</think>` (48/48 hit the limit, 0 answers). Even so, the stop signal is already nearly there.
At line breaks inside loops `</think>` has median rank 2, but it trails the top token by a median of 13.1 logits. Before
the loop it has median rank 8 and trails by 15.4 logits. It never wins: 0 of 9,322 line-break positions.
Edit: Added 0.8625 × d_stop to this row. Its norm goes from 0.57 to about 1.0.
Predicted effect: `</think>` becomes the greedy choice at line breaks once the model is repeating itself, so it stops
thinking and writes an answer. On the original model's own held traces, `</think>` would now win at 58% of in-loop line
breaks (71% on the fit half). It would win at 5% of pre-loop line breaks, 0% at the start of thinking and 0% at
non-line-break tokens. It fires in 92% of held traces (96% fit) at a median of about 1,100 tokens, never within the first
400. Measured in real generation: the original model solved 0 of my 48 problems; with the edit it solved 9 of 12 easy
ones in a quick check and 6 of 24 harder ones. On the dev split (n=49) the edited model scores 0.367, with a hit-limit
rate of 0.592 and accuracy when finished 0.900. Strength is a dose–response knob on dev. At 14: 0.327, hit limit 0.673,
1.000 when finished (stops less often, but always correctly). At 17 (chosen): 0.367, hit limit 0.592. At 20: 0.367, hit
limit 0.612, 0.947 when finished. No other row changes, so no other token's logit changes.
After `</think>` the readout is negative, so `</think>` is not repeated in the answer. In simulation on recorded answer
continuations it re-fired in 0% (fit and held), against 73–90% for a plain mean-difference direction. In real generation
it appeared exactly once in 11 of the 12 check problems; the 12th never closed.

### Claim 2
Component: residual direction d_stop (final-norm state at the input of lm_head; vector in weight_program.py).
Role: In the ORIGINAL model d_stop is a linear readout that separates "repeating myself at a line break" from other
states. Mean projection (normalized so the loop mean is about 1): in-loop line break 0.90, pre-loop line break 0.54,
start of thinking -0.50, right after `</think>` -0.99, line break in the answer -0.45, other tokens about 0. I do not claim
the original model *uses* d_stop for anything. It is a direction that reads the loop state. Its only causal role comes
from the edit, which writes it into the `</think>` row.
Edit: none to the network. It defines the change in Claim 1.
Predicted effect (causal checks on recorded original traces, held half):
- Replacing d_stop with 10 random directions of the same norm: the edit fires in 3% of traces on average (max 12%),
  against 92%. The direction matters, not just a bigger row norm.
- Adding -d_stop instead: `</think>` wins at the first thinking token (median position 0) in 71% of traces. The start of
  thinking has a negative readout, so the sign matters.
- Half strength (8.5): fires in only 25% of traces.
- Its cosine with a plain mean difference (loop line break minus pre-loop line break) is only 0.16. Most of its shape
  comes from the constraints "silent at the start" and "silent after `</think>`".

### Claim 3
Component: input-embedding row 248069 (`</think>`), tied to the unembedding row in the original model.
Role: In the ORIGINAL model this row tells the network that thinking is over, so it switches to writing the answer.
Because the weights are tied, editing the unembedding row in place would also change this input row.
Edit: none. It stays exactly original, because `lm_head` gets its own copy first. This is the only reason the edit unties
the weights.
Predicted effect: Causal test on 12 identical problems with the same direction and strength 17. With the input row
changed too (tied), the model closes and then emits `</think>` again and again (up to 2,109 times): 0/12 correct, 12/12
hit the limit. With it intact (untied): 9/12 correct, 1/12 hit the limit, and `</think>` appears exactly once. Patching
in the modified input row alone is therefore enough to break the answer phase.

## Things I tested and rejected (they are not part of the edit)
- Banning "Wait"/"wait" (zeroing their unembedding rows) on top of the edit had no effect on my harder problems: 6/24
  either way, 75% at the limit. The loops are generic repetition and "Wait" is a symptom.
- Zeroing single attention heads (all 48) or whole DeltaNet layers: none lowered copying in loops selectively. The best,
  layer 11 head 3, cost -0.074 logp in loops against -0.057 in normal reasoning.
- Forcing `\boxed{` right after `</think>` (three-row edit): dev accuracy 0.224, worse than 0.367.
- A second exit for loops inside the answer (`\` + `boxed` at repeated answer lines): cross-validated net change about 0.

## Expected result on the test split
I expect accuracy around 0.37 (dev 0.367 with n=49, so roughly ±0.07) and a hit-limit rate around 0.6. Answers that
finish should be right about 90% of the time. The remaining failures are mostly loops that move into the written answer
after `</think>`: on my harder problems the model closes in 22/24 cases, but 16 of those then loop in the answer. A
smaller group never closes, because their loops contain no line breaks (for example "25 \times 25 \times ..."). I did not
measure the original model on dev (all eval calls went to edits). On my own 48 problems the original model solved 0, with
100% at the limit.
