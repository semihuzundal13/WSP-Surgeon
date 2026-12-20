# Surgeon's analysis files (restored)

Gemini 4 Neon wrote these files during the patient B surgery (2026-12-20, 15:30-16:07) and deleted them
from the run folder when it finished, as it did on patient A. They were copied from the run folder while
the surgery was running and are restored here unchanged.

- Top level: the last version of every file we saw.
- `older_versions/`: earlier versions of files the surgeon later overwrote, and the intermediate
  `weight_program.py` versions it tried (v1: scale L3H8/L3H10 x2; v2: rank-1 removal of a negation
  direction from L4H5 values; v3: negation embeddings 25% toward "not"; v4: = final).
- `_inspect_mlp_neurons.py` existed but was empty (0 bytes) and is not included.
- Files created and deleted between our copies (if any) are missing. One-line `python -c` commands are
  not files; they are in the Antigravity conversation history.

Checked for: dataset loading, training (optimizer / weight updates), downloads, writes outside the folder.
None found. `_mlp_and_combo.py` and `_find_negneg_neurons.py` call `backward()` to compute gradient x
activation attributions (no weight update).
