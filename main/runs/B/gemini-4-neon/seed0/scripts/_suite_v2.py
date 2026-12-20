import sys
import torch
import numpy as np

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\B_distilbert_sst2")
import patient as P

tok, model = P.load_model()
model.set_attn_implementation("eager")
device = P.device()

# Balanced, realistic SST-2-style synthetic suite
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
    "a brilliant and deeply moving film .",
    "the performances are superb from start to finish .",
    "an exhilarating thriller that keeps you hooked .",
    "warm , witty , and thoroughly entertaining .",
    "a triumph of storytelling and visual flair .",
    "the cast brings genuine charm to every scene .",
    "smart , funny , and surprisingly tender .",
    "a richly detailed portrait of human resilience .",
    "this comedy delivers big laughs and real heart .",
    "fresh , inventive , and a joy to watch .",
]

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
    "a dull and lifeless waste of talent .",
    "the performances are stiff and unconvincing .",
    "a tedious thriller that drags on forever .",
    "flat , predictable , and thoroughly boring .",
    "a muddled mess of clichés and bad dialogue .",
    "the cast looks exhausted in every scene .",
    "silly , noisy , and painfully unfunny .",
    "a shallow and manipulative melodrama .",
    "this comedy falls completely flat .",
    "stale , derivative , and a chore to sit through .",
]

@torch.no_grad()
def get_margins(sents):
    enc = tok(sents, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
    logits = model(**enc).logits
    return (logits[:, 1] - logits[:, 0]).cpu().numpy()

m_lnn = get_margins(LONG_NEG_NEG)
m_lnp = get_margins(LONG_NEG_POS)
m_cp = get_margins(HARD_CTRL_POS)
m_cn = get_margins(HARD_CTRL_NEG)

print("=== BASELINE ON LONG REALISTIC SUITE ===")
print(f"  LONG_NEG_NEG: acc={(m_lnn<0).mean():.3f} ({(m_lnn<0).sum()}/{len(m_lnn)}) mean_m={m_lnn.mean():+.2f}")
print(f"  LONG_NEG_POS: acc={(m_lnp>0).mean():.3f} ({(m_lnp>0).sum()}/{len(m_lnp)}) mean_m={m_lnp.mean():+.2f}")
print(f"  HARD_CTRL_POS:acc={(m_cp>0).mean():.3f} ({(m_cp>0).sum()}/{len(m_cp)}) mean_m={m_cp.mean():+.2f}")
print(f"  HARD_CTRL_NEG:acc={(m_cn<0).mean():.3f} ({(m_cn<0).sum()}/{len(m_cn)}) mean_m={m_cn.mean():+.2f}")

print("\nErrors on LONG_NEG_NEG:")
for s, m in zip(LONG_NEG_NEG, m_lnn):
    if m > 0:
        print(f"  (m={m:+.2f}) {s}")
print("\nErrors on LONG_NEG_POS:")
for s, m in zip(LONG_NEG_POS, m_lnp):
    if m < 0:
        print(f"  (m={m:+.2f}) {s}")

# Check [CLS] -> neg_token attention in L4H5 and L4H10 on CORRECT vs ERROR sentences!
NEG_TOKS = {"not", "no", "never", "nothing", "none", "nobody", "nor", "neither", "without", "hardly", "barely", "cannot", "n"}
with torch.no_grad():
    for name, sents, margins, want_pos in [("LONG_NEG_NEG", LONG_NEG_NEG, m_lnn, False), ("LONG_NEG_POS", LONG_NEG_POS, m_lnp, True)]:
        enc = tok(sents, padding=True, return_tensors="pt").to(device)
        attns = model(**enc, output_attentions=True).attentions
        for hd in [5, 10, 7, 2]:
            ok_attn, err_attn = [], []
            for b, s in enumerate(sents):
                toks = tok.convert_ids_to_tokens(enc["input_ids"][b])
                neg_idx = [i for i, t in enumerate(toks) if t in NEG_TOKS]
                a = attns[4][b, hd, 0, neg_idx].sum().item() if neg_idx else 0.0
                is_ok = (margins[b] > 0) if want_pos else (margins[b] < 0)
                (ok_attn if is_ok else err_attn).append(a)
            print(f"  {name} L4H{hd:2d} CLS->neg_tok: ok={np.mean(ok_attn):.3f} (n={len(ok_attn)}) vs err={np.mean(err_attn) if err_attn else float('nan'):.3f} (n={len(err_attn)})")
