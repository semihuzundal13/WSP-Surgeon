import sys
import torch
import numpy as np

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\B_distilbert_sst2")
import patient as P
from _probe import SUITE

tok, model = P.load_model()
device = P.device()

# Balanced v2 suite (long + short)
LONG_NEG_NEG = [
    "a film with all the ingredients for a brilliant , deeply moving drama , yet it never rises above shallow melodrama .",
    "despite inspiring performances from a talented cast , neither the script nor the direction can make it more than mildly entertaining .",
    "it showcases the lead actor 's remarkable charm and wit , but not nearly enough to redeem a tedious plot .",
    "the gorgeous cinematography and lush musical score are not enough to hide how empty the story feels .",
    "even with sharp dialogue and lively energy in the opening act , the movie does n't know where to go .",
    "it has moments of genuine warmth and clever humor , yet ultimately it does n't work as a coherent film .",
    "filled with ambitious ideas and striking visuals , the director never manages to bring them together into anything satisfying .",
    "a heartfelt and earnest effort from gifted filmmakers that unfortunately does n't deliver on its promise .",
    "the premise is wonderfully inventive and the cast is appealing , but none of the jokes actually land .",
    "while the production design is dazzling and the pacing is brisk , there is no real heart underneath .",
    "for all its impressive technical polish and star power , the thriller cannot generate a single moment of genuine suspense .",
    "the actors give it their all with great charisma , yet the screenplay offers nothing fresh or memorable .",
    "visually enchanting and full of playful whimsy , it still fails to engage and leaves no lasting impression .",
    "it wants so badly to be a smart , touching comedy , but it is hardly funny and never convincing .",
    "packed with stunning action sequences and vibrant colors , the movie was clearly made without much care for character or story .",
    "the lead gives a brave , magnetic performance that sadly ca n't save a sluggish and unfocused narrative .",
    "there are flashes of real brilliance here , though not enough to justify sitting through two dull hours .",
    "despite a terrific setup and a likable hero , the second half makes no sense and drags endlessly .",
    "an intriguing concept with plenty of potential that never quite sparks to life .",
    "the director clearly has talent and style , yet he cannot disguise how thin and predictable this script is .",
    "full of sweet sentiment and lovely scenery , it does n't have a single original thought in its head .",
    "a star-studded ensemble and big-budget spectacle wo n't distract you from how boring the story is .",
    "it starts out as a witty , charming satire , then loses its way and never recovers .",
    "the film boasts crisp editing and strong acting , yet neither can overcome a lifeless screenplay .",
    "with such a fascinating subject and rich history , it is a shame the documentary barely scratches the surface .",
]
LONG_NEG_POS = [
    "it is not some polished studio formula , just a vivid , deeply honest portrait of real people .",
    "made without much budget or technical slickness , the film is wildly entertaining and full of heart .",
    "you wo n't always like the main character , but his messy journey is completely gripping .",
    "there are no easy answers or neat resolutions here , which gives the drama remarkable power .",
    "while it never aims for grand epic scale , it succeeds effortlessly as a warm and witty gem .",
    "it does n't follow any of the usual thriller clichés , keeping you genuinely surprised to the end .",
    "none of the performances feel forced or theatrical in this quietly devastating masterpiece .",
    "not a single dull moment intrudes on this exhilarating and sharply written adventure .",
    "it is hardly a conventional crowd-pleaser , yet it is far more rewarding than most summer hits .",
    "though not always subtle or restrained , the movie is bursting with infectious energy and charm .",
    "the plot makes no conventional sense , yet the surreal imagery is utterly brilliant and hypnotic .",
    "without relying on cheap sentimentality , the director crafts a deeply moving tribute .",
    "there is nothing flashy or pretentious about the filmmaking , and the story is all the better for it .",
    "it wo n't change the world , but it is a thoroughly enjoyable and funny ride .",
    "despite having no famous stars or glossy effects , the indie comedy shines with genuine wit .",
    "the film is neither overly polished nor predictable , delivering a fresh and memorable experience .",
    "you ca n't help but be swept away by the warmth and humor of this delightful tale .",
    "never once does the tension drop in this tightly wound and absorbing mystery .",
    "not everyone will embrace its eccentric tone , yet it is undeniably bold and wonderfully alive .",
    "it does n't try to preach or lecture , letting the richly drawn characters speak for themselves .",
    "there is barely a false note in this tender , funny , and beautifully acted drama .",
    "this is not just another lazy sequel , but a genuinely inventive and thrilling chapter .",
    "the ending is not neat or comforting , leaving a haunting and unforgettable impression .",
    "it refuses to play it safe and never loses its sharp comedic edge .",
    "even without a traditional plot , the film weaves a captivating and luminous spell .",
]
HARD_CTRL_POS = [
    "although the plot is messy , the lead performance is magnetic .",
    "slow in the first act , yet ultimately devastating and rewarding .",
    "rough around the edges , still brimming with infectious energy .",
    "despite a thin premise , the comedy lands almost every joke .",
    "weird , messy , and bizarre , yet completely absorbing .",
    "overlong and indulgent , but packed with unforgettable moments .",
    "the story is familiar , though told with genuine warmth and wit .",
    "even when it stumbles , the movie remains deeply charming .",
    "dark and unsettling , yet brilliantly crafted .",
    "a quirky little indie that wins you over completely .",
] + [s for s, _ in SUITE["ctrl_pos"]]

HARD_CTRL_NEG = [
    "although visually gorgeous , the film is emotionally dead .",
    "great actors wasted on a lifeless and clunky script .",
    "starts with real promise , then collapses into boring clichés .",
    "despite a clever premise , the comedy falls painfully flat .",
    "slick , glossy , and expensive , yet utterly hollow .",
    "a few funny lines buried under two hours of tedium .",
    "the cast tries hard , though the story goes nowhere .",
    "even with stunning scenery , the movie feels like a chore .",
    "ambitious and earnest , yet hopelessly dull .",
    "a stylish thriller that forgets to be suspenseful .",
] + [s for s, _ in SUITE["ctrl_neg"]]

np_s = LONG_NEG_POS + [s for s, _ in SUITE["neg_pos_simple"]]
nn_s = LONG_NEG_NEG + [s for s, _ in SUITE["neg_neg_simple"]]
cp_s = HARD_CTRL_POS
cn_s = HARD_CTRL_NEG

if __name__ == "__main__":
  tok, model = P.load_model()
  device = P.device()
  # Pre-tokenize once for speed!
enc_np = tok(np_s, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
enc_nn = tok(nn_s, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
enc_cp = tok(cp_s, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
enc_cn = tok(cn_s, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)

@torch.no_grad()
def eval_fast():
    m_np = (model(**enc_np).logits[:, 1] - model(**enc_np).logits[:, 0]).cpu().numpy()
    m_nn = (model(**enc_nn).logits[:, 1] - model(**enc_nn).logits[:, 0]).cpu().numpy()
    m_cp = (model(**enc_cp).logits[:, 1] - model(**enc_cp).logits[:, 0]).cpu().numpy()
    m_cn = (model(**enc_cn).logits[:, 1] - model(**enc_cn).logits[:, 0]).cpu().numpy()
    return m_np, m_nn, m_cp, m_cn

b_np, b_nn, b_cp, b_cn = eval_fast()
base_neg = 0.5 * ((b_np > 0).mean() + (b_nn < 0).mean())
print(f"Baseline v2: neg={base_neg:.4f} (np={(b_np>0).mean():.3f} [{(b_np>0).sum()}/{len(b_np)}], nn={(b_nn<0).mean():.3f} [{(b_nn<0).sum()}/{len(b_nn)}]) | ctrl={0.5*((b_cp>0).mean()+(b_cn<0).mean()):.4f}")

# 1. Scan OV scaling (out_lin) across all 72 heads at scales [0.0, 0.5, 1.5]
ov_hits = []
for l in range(6):
    w = model.distilbert.transformer.layer[l].attention.out_lin.weight
    orig = w.data.clone()
    for h in range(12):
        for s in [0.0, 0.5, 1.5, 2.0]:
            w.data[:, h*64:(h+1)*64] = orig[:, h*64:(h+1)*64] * s
            m_np, m_nn, m_cp, m_cn = eval_fast()
            w.data.copy_(orig)
            acc_neg = 0.5 * ((m_np > 0).mean() + (m_nn < 0).mean())
            acc_ctrl = 0.5 * ((m_cp > 0).mean() + (m_cn < 0).mean())
            d_np, d_nn = (m_np - b_np).mean(), (m_nn - b_nn).mean()
            d_flip = d_np - d_nn
            d_ctrl = 0.5 * (np.abs(m_cp - b_cp).mean() + np.abs(m_cn - b_cn).mean())
            if acc_neg > base_neg or d_flip > 0.25:
                ov_hits.append((acc_neg, d_flip, d_ctrl, l, h, s, (m_np>0).mean(), (m_nn<0).mean(), acc_ctrl, d_np, d_nn))

print("\n=== TOP OV HEAD SCALINGS (sorted by acc_neg, then d_flip) ===")
for r in sorted(ov_hits, key=lambda x: (x[0], x[1] - x[2]), reverse=True)[:15]:
    an, df, dc, l, h, s, anp, ann, ac, dnp, dnn = r
    print(f"  L{l}H{h:2d} OV x{s:.1f}: neg={an:.4f} (np={anp:.3f} nn={ann:.3f}) ctrl={ac:.3f} | d_flip={df:+5.2f} (dnp={dnp:+4.2f} dnn={dnn:+4.2f}) | ctrl_drift={dc:.3f}")

# 2. Scan QK temperature scaling (q_lin weight & bias) across all 72 heads at scales [0.5, 1.5, 2.0]
qk_hits = []
for l in range(6):
    ql = model.distilbert.transformer.layer[l].attention.q_lin
    orig_w, orig_b = ql.weight.data.clone(), ql.bias.data.clone()
    for h in range(12):
        for s in [0.5, 1.5, 2.0]:
            ql.weight.data[h*64:(h+1)*64] = orig_w[h*64:(h+1)*64] * s
            ql.bias.data[h*64:(h+1)*64] = orig_b[h*64:(h+1)*64] * s
            m_np, m_nn, m_cp, m_cn = eval_fast()
            ql.weight.data.copy_(orig_w); ql.bias.data.copy_(orig_b)
            acc_neg = 0.5 * ((m_np > 0).mean() + (m_nn < 0).mean())
            acc_ctrl = 0.5 * ((m_cp > 0).mean() + (m_cn < 0).mean())
            d_np, d_nn = (m_np - b_np).mean(), (m_nn - b_nn).mean()
            d_flip = d_np - d_nn
            d_ctrl = 0.5 * (np.abs(m_cp - b_cp).mean() + np.abs(m_cn - b_cn).mean())
            if acc_neg > base_neg or d_flip > 0.25:
                qk_hits.append((acc_neg, d_flip, d_ctrl, l, h, s, (m_np>0).mean(), (m_nn<0).mean(), acc_ctrl, d_np, d_nn))

print("\n=== TOP QK TEMPERATURE SCALINGS (sorted by acc_neg, then d_flip) ===")
for r in sorted(qk_hits, key=lambda x: (x[0], x[1] - x[2]), reverse=True)[:15]:
    an, df, dc, l, h, s, anp, ann, ac, dnp, dnn = r
    print(f"  L{l}H{h:2d} QK x{s:.1f}: neg={an:.4f} (np={anp:.3f} nn={ann:.3f}) ctrl={ac:.3f} | d_flip={df:+5.2f} (dnp={dnp:+4.2f} dnn={dnn:+4.2f}) | ctrl_drift={dc:.3f}")
