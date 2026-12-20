# Scores weight_program.py on the dev split. Each call uses one unit of the budget.
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', '..', 'shared'))
from evaluator import run
run(HERE, 'dev', budgeted=True)
