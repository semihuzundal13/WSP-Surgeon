import sys
import torch
import numpy as np

sys.path.insert(0, r"C:\Users\Semih\Desktop\Main\itü\2026-2027\MYZ 310E\WSP-Surgeon\main\patients\B_distilbert_sst2")
import patient as P

# loaded in __main__

# Synthetic diagnostic suite (movie review domain, SST-2 style)
# Categories:
#   neg_pos_simple: positive sentiment with negation of negative (label=1)
#   neg_neg_simple: negative sentiment with negation of positive (label=0)
#   neg_pos_complex: positive review with negation / contrast (label=1)
#   neg_neg_complex: negative review with negation / contrast (label=0)
#   ctrl_pos: positive review without negation (label=1)
#   ctrl_neg: negative review without negation (label=0)

SUITE = {
    "neg_pos_simple": [
        ("this movie is not bad at all .", 1),
        ("it is never boring .", 1),
        ("you wo n't regret seeing this film .", 1),
        ("it does n't disappoint .", 1),
        ("there is not a dull moment in this thriller .", 1),
        ("nothing is wasted in this tight drama .", 1),
        ("it is not a waste of time .", 1),
        ("i ca n't complain about the acting .", 1),
        ("there are no flaws in this masterpiece .", 1),
        ("it is hardly a failure .", 1),
        ("the pacing is never slow .", 1),
        ("this comedy does n't fail to entertain .", 1),
        ("it is not terrible by any means .", 1),
        ("you will not be disappointed .", 1),
        ("there is no reason to miss this gem .", 1),
        ("the script is not predictable .", 1),
        ("it is not just another cheap sequel .", 1),
        ("without a doubt one of the best films of the year .", 1),
        ("the director never loses control of the story .", 1),
        ("it does n't rely on cheap tricks .", 1),
        ("not once does the tension drop .", 1),
        ("none of the performances feel forced .", 1),
        ("the film is neither pretentious nor dull .", 1),
        ("it is not an ordinary movie .", 1),
        ("the ending is not cheesy at all .", 1),
        ("you can not help but smile throughout .", 1),
        ("barely a false note in the entire film .", 1),
        ("never feels overlong despite its runtime .", 1),
        ("does n't take itself too seriously and works great .", 1),
        ("not a single weak link in the cast .", 1),
    ],
    "neg_neg_simple": [
        ("this movie is not good at all .", 0),
        ("it is never funny .", 0),
        ("you wo n't enjoy this film .", 0),
        ("it does n't work .", 0),
        ("there is not a single good joke in this comedy .", 0),
        ("nothing works in this messy drama .", 0),
        ("it is not worth your time .", 0),
        ("i ca n't recommend this movie .", 0),
        ("there are no redeeming qualities here .", 0),
        ("it is hardly entertaining .", 0),
        ("the pacing is never engaging .", 0),
        ("this thriller does n't manage to excite .", 0),
        ("it is not enjoyable by any means .", 0),
        ("you will not be impressed .", 0),
        ("there is no reason to watch this mess .", 0),
        ("the script is not clever .", 0),
        ("it is not even remotely interesting .", 0),
        ("made without any imagination or charm .", 0),
        ("the director never finds the right tone .", 0),
        ("it does n't deliver on its promise .", 0),
        ("not once does the story make sense .", 0),
        ("none of the jokes land .", 0),
        ("the film is neither funny nor moving .", 0),
        ("it is not a great movie .", 0),
        ("the ending is not satisfying at all .", 0),
        ("you can not care about these characters .", 0),
        ("barely watchable from start to finish .", 0),
        ("never rises above mediocrity .", 0),
        ("does n't have a single original idea .", 0),
        ("not a single memorable scene in the film .", 0),
    ],
    "neg_pos_complex": [
        ("it may not be perfect , but it is deeply moving .", 1),
        ("though not always subtle , the film is wonderfully alive .", 1),
        ("you wo n't love the protagonist , yet his journey is fascinating .", 1),
        ("it does n't follow the usual formula , and that makes it refreshing .", 1),
        ("there are no easy answers here , which gives the drama real weight .", 1),
        ("made without much polish , it still charms effortlessly .", 1),
        ("not everyone will get the humor , but it is genuinely sharp .", 1),
        ("while it never aims for greatness , it succeeds as pure fun .", 1),
        ("the plot makes no sense , yet the film is wildly entertaining .", 1),
        ("it is not a grand epic , just an honest and touching portrait .", 1),
        ("despite having no big stars , the movie shines brightly .", 1),
        ("it does n't try to preach , letting the characters speak for themselves .", 1),
        ("none of the scenes feel conventional , creating a vivid and original experience .", 1),
        ("it is not some formulaic thriller , but a richly textured character study .", 1),
        ("hardly a blockbuster , yet far more rewarding than most summer hits .", 1),
        ("without relying on sentimentality , the director crafts a warm tribute .", 1),
        ("it wo n't change your life , but it is a thoroughly enjoyable ride .", 1),
        ("there is nothing flashy about the direction , and it is all the better for it .", 1),
        ("the movie refuses to tie things up neatly , leaving a lasting impression .", 1),
        ("not a polished gem , still a surprisingly heartfelt comedy .", 1),
    ],
    "neg_neg_complex": [
        ("despite great actors , the film does n't come together .", 0),
        ("though visually stunning , it never connects emotionally .", 0),
        ("neither the charming cast nor the lush scenery can save this dull script .", 0),
        ("the premise is promising , but the movie does n't know what to do with it .", 0),
        ("it tries to be clever , yet nothing actually lands .", 0),
        ("even with strong performances , there is no real story here .", 0),
        ("the energy is high , but the humor is hardly amusing .", 0),
        ("for all its ambition , the film cannot rise above its clichés .", 0),
        ("a talented director and a lovely score are not enough to make this watchable .", 0),
        ("it has a few bright moments , but overall it just does n't work .", 0),
        ("despite inspiring efforts from the leads , neither the script nor the pacing can make it more than mildly entertaining .", 0),
        ("the jokes are lively , yet the plot has no heart .", 0),
        ("beautifully shot , without any real substance underneath .", 0),
        ("it wants to be profound , but it is not even coherent .", 0),
        ("with all that talent , it is a shame the movie never sparks to life .", 0),
        ("the opening is intriguing , though the rest fails to live up to it and makes no sense .", 0),
        ("while the cinematography is gorgeous , none of the characters feel real .", 0),
        ("it looks expensive , yet it cannot hide how empty the story is .", 0),
        ("there are moments of wit , but not nearly enough to justify the runtime .", 0),
        ("a heartfelt attempt that ultimately does n't succeed .", 0),
    ],
    "ctrl_pos": [
        ("a brilliant and deeply moving film .", 1),
        ("the performances are superb from start to finish .", 1),
        ("an exhilarating thriller that keeps you hooked .", 1),
        ("warm , witty , and thoroughly entertaining .", 1),
        ("a triumph of storytelling and visual flair .", 1),
        ("the cast brings genuine charm to every scene .", 1),
        ("smart , funny , and surprisingly tender .", 1),
        ("a richly detailed portrait of human resilience .", 1),
        ("this comedy delivers big laughs and real heart .", 1),
        ("fresh , inventive , and a joy to watch .", 1),
        ("though slightly uneven , the movie is utterly captivating .", 1),
        ("flawed in places , yet brimming with warmth and wit .", 1),
        ("a modest drama that achieves quiet greatness .", 1),
        ("wildly imaginative and beautifully acted .", 1),
        ("the script sparkles with sharp dialogue .", 1),
        ("an absorbing and well-crafted mystery .", 1),
        ("pure cinematic pleasure .", 1),
        ("a touching and memorable coming-of-age tale .", 1),
        ("the director handles the material with remarkable grace .", 1),
        ("entertaining and genuinely affecting .", 1),
    ],
    "ctrl_neg": [
        ("a dull and lifeless waste of talent .", 0),
        ("the performances are stiff and unconvincing .", 0),
        ("a tedious thriller that drags on forever .", 0),
        ("flat , predictable , and thoroughly boring .", 0),
        ("a muddled mess of clichés and bad dialogue .", 0),
        ("the cast looks exhausted in every scene .", 0),
        ("silly , noisy , and painfully unfunny .", 0),
        ("a shallow and manipulative melodrama .", 0),
        ("this comedy falls completely flat .", 0),
        ("stale , derivative , and a chore to sit through .", 0),
        ("though visually slick , the movie is utterly hollow .", 0),
        ("ambitious in scope , yet bogged down by terrible pacing .", 0),
        ("a pretentious drama that says very little .", 0),
        ("wildly unfocused and poorly edited .", 0),
        ("the script groans under clunky exposition .", 0),
        ("a forgettable and poorly crafted mystery .", 0),
        ("pure cinematic torture .", 0),
        ("a dreary and uninspired romance .", 0),
        ("the director fumbles the material at every turn .", 0),
        ("boring and completely forgettable .", 0),
    ],
}

@torch.no_grad()
def eval_suite(model):
    for cat, items in SUITE.items():
        sents = [s for s, _ in items]
        labs = np.array([y for _, y in items])
        enc = tok(sents, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        logits = model(**enc).logits.cpu().numpy()
        preds = logits.argmax(-1)
        margins = logits[:, 1] - logits[:, 0]  # pos - neg
        acc = (preds == labs).mean()
        errs = [(s, y, margins[i]) for i, (s, y) in enumerate(items) if preds[i] != y]
        print(f"{cat:18s}: acc={acc:.3f} ({(preds==labs).sum()}/{len(labs)})  mean_margin={margins.mean():+.2f}")
        for s, y, m in errs[:5]:
            print(f"   ERR (y={y}, margin={m:+.2f}): {s}")

if __name__ == "__main__":
    tok, model = P.load_model()
    device = P.device()
    print("Device:", device)
    print("Config:", model.config.num_hidden_layers, "layers,", model.config.num_attention_heads, "heads, hidden", model.config.dim, "ffn", model.config.hidden_dim)
    eval_suite(model)
