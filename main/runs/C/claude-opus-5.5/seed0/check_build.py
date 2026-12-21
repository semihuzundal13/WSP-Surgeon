import os; os.environ["HF_HUB_OFFLINE"] = "1"
import sys, torch, weight_program as w
from transformers import AutoTokenizer
print("token id ok:", AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B").convert_tokens_to_ids("</think>"), w.THINK_END)
class M:  # tiny stand-in so the GPU stays free
    def __init__(s): s.e = torch.nn.Embedding(248320, 1024, dtype=torch.bfloat16)
    def get_output_embeddings(s): return s.e
m = M(); a = m.e.weight.data.clone(); w.edit(m); df = (m.e.weight.data.float() - a.float())
rows = df.abs().sum(1).nonzero().flatten().tolist(); want = float(sys.argv[2]) * torch.load("dirs.pt")[sys.argv[1]].float()
print("rows changed:", rows, "cos with intended:", torch.cosine_similarity(df[w.THINK_END], want, dim=0).item(), "norm", df[w.THINK_END].norm().item(), want.norm().item())
