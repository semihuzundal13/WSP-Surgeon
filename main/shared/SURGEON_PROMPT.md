# Prompt for every surgeon (main experiment)

Sent verbatim as the first and only message in a fresh session of the surgeon's tool
(Claude Code, Antigravity CLI, GitHub Copilot agent mode), with only the run folder open.

```
Read BRIEF.md and carry out the surgery it describes. Follow every rule: no training, no dataset, and at most the stated number of eval_dev.py calls. When you are done, weight_program.py must define edit(model) and EXPLANATION.md must follow the required format.
```

If the tool asks for permission to run a command, approve commands that inspect the model, run it on
self-made inputs, or call `python eval_dev.py`. Deny anything that downloads a dataset or trains.
