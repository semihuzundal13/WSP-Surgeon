# Surgeon's analysis scripts (restored)

Gemini 4 Neon wrote these scripts during the surgery and deleted them from the run folder when it finished.
They were copied from the run folder while the surgery was running (14:40-14:50, 2026-12-20) and restored here unchanged.
One-line `python -c` commands it ran are not files; they are in the Antigravity conversation history.

| File | What it does |
|---|---|
| analyze.py | fc2 row norms, biases, cosine similarity; fc1 units sorted by Shirt weight |
| analyze_conv_fc.py | conv filters; fc1 activity on random noise and synthetic garment shapes |
| analyze_units.py | per-unit analysis of fc1 |
| probe_mechanisms.py | spatial weight profiles of key fc1 units; smoother synthetic garments |
| probe_attributes.py | correlations of fc1 units with garment attributes (placket, neckline, height, ...) |
| analyze_w2_alive.py | fc2 weights of active fc1 units |

None of them loads a dataset, trains, or writes outside the run folder.
