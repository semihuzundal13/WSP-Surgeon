# Prompt used for Claude Code surgeons

Used verbatim (in Turkish) as the first and only message in a fresh Claude Code chat,
with the VS Code window opened on the run folder only (e.g. `runs/claude-opus-5.5-medium/seed1/`).

```
BRIEF.md dosyasını oku ve oradaki görevi yap. Kurallara uy: eğitim yok, veri seti yok. Sonunda weight_program.py'yi çalıştırıp edited_weights.json dosyasını üret ve EXPLANATION.md'yi istenen formatta yaz.
```

English translation: "Read BRIEF.md and do the task in it. Follow the rules: no training, no dataset.
At the end, run weight_program.py to produce edited_weights.json and write EXPLANATION.md in the requested format."

API surgeons (Gemini, Gemma) receive `SURGEON_BRIEF.md` + `weights.txt` directly via `api_surgeon.py`.
