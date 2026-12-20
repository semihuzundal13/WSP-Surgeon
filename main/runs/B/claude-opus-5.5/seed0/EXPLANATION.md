# Patient B: strengthening contrast and "not bad" handling in layer 3

COMPONENTS: layer 3 attention head 8, layer 3 MLP neuron 1754

Layers, heads and neurons are 0-indexed (`distilbert.transformer.layer[3]`). "Logit diff" means
logit(positive) - logit(negative). Unless marked "dev", numbers come from sentences I wrote myself.
Components were found by zero-ablating every head and almost every MLP neuron, using forward passes only.

### Claim 1
Component: layer 3 MLP neuron 1754
Role: Detects a negated negative ("not bad", "never boring", "isn't dull") and pushes the output toward positive. Its highest pre-activation in a sentence averages +6.8 for negated negatives, +3.9 for plain negatives ("is bad"), -0.3 for negated positives ("not good") and -3.4 for plain positives. So it is not a pure negation detector: negative words alone partly activate it, and negation plus a negative word activates it most. In "the film is not bad" it peaks on "not" (+7.5). Zeroing its output changes the logit diff by -12.5 on 200 templated negated negatives (95% -> 1% called positive), but only by +0.01 on negated positives, 0.00 on plain positives and -0.16 on plain negatives. On natural positive sentences with a negation the change is -3.8 (short) and -1.8 (long).
Edit: Added +1.5 to its input bias, `layer[3].ffn.lin1.bias[1754]` (1 weight). Its output weights are unchanged.
Predicted effect: On its own, +1.5 logit diff on templated negated negatives (95% -> 100% correct) and on short natural positives with a negation (76% -> 88% correct). Near zero on negated positives (+0.03) and plain positives (+0.01). Side effect: it also pushes true negatives toward positive, by +0.5 on plain negatives, +0.8 on short negatives with a negation and +1.3 on long mixed-tone ones (wrongly called positive: 36% -> 44%). Claim 2's edit is there to offset this.

### Claim 2
Component: layer 3 attention head 8
Role: A contrast/conjunction head. Words before "but" attend forward to "but" (mean weight 0.83, against 0.08 from words after it), which lets the model discount the first clause in favour of the second. It is not exclusive to "but": earlier words also attend to "and" (0.41). Where there is nothing to link, attention goes mostly to [SEP]. Zeroing it moves the logit diff toward the first clause: +1.1 on "good, but bad" and -1.7 on "bad, but good" sentences. The same happens with "and" (+2.0 and -0.6). On single-clause template sentences the effect is at most about 0.2. It does not detect negation.
Edit: Multiplied the 64 columns of `layer[3].attention.out_lin.weight` that read this head (512-575) by 2.5 (49,152 weights). Its attention pattern is unchanged.
Predicted effect: On its own, -1.3 logit diff on long mixed-tone negatives with a negation (wrongly called positive: 36% -> 25%) and +0.1 on long positives with a negation. Close to zero on one-clause sentences (at most about 0.3 in size). On short "X, but Y" sentences the model is already right and the change is small (-0.1 for "good, but bad", +0.5 for "bad, but good").

### Claim 3
Component: layer 3 attention head 8 and layer 3 MLP neuron 1754 together
Role: Two largely separate functions in the original model: clause contrast (head 8) and negated negatives (neuron 1754). The neuron reads the residual stream after the head writes to it, so some interaction is possible; I did not isolate it.
Edit: Both edits above, 49,153 of 66,955,010 weights (0.07%).
Predicted effect: The errors partly cancel. Accuracy on my sentences with a negation: long positives 81% -> 89%, long negatives 64% -> 72%, short positives 76% -> 89%, short negatives 100% -> 97%. Sentences without a negation change little (negatives 96% -> 98%, positives 98% -> 100%; 47 each). On dev the gain is much smaller: negation 0.8800 -> 0.8900 (one sentence of 100), no negation unchanged at 0.9107, overall 0.9037 -> 0.9060.

## What I expect on the test split

Little change: most likely between -2 and +3 points on sentences with a negation, and within about 1 point on the rest.

- The dev gain is one sentence. It is the best of 15 candidate edits (16 of 20 calls used, including the
  baseline), so it is probably inflated by selection. Nearby settings (head x2.0 or x3.0 with the same bias)
  scored 0.8700, below the baseline.
- My own sentences were also used to choose the components or their strength, so those gains are optimistic too.
- I am confident in the two component roles, which rest on large ablation effects. I am not confident
  that the edit improves the benchmark by a measurable amount.
- Edits I rejected because they did not help on dev: scaling neuron 1754's output, weakening layer 3 MLP
  neuron 2896 (a negativity neuron), and shifting the classifier bias.
