import os; os.environ["HF_HUB_OFFLINE"] = "1"  # model is cached; hub requests hung once
import sys, json, time, torch
sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\C_qwen_math")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import patient as P
