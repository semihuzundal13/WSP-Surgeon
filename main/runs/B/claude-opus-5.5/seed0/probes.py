"""Self-written probe sentences (no dataset). label 1=positive 0=negative."""
import itertools
P_ADJ="good great funny charming compelling moving clever original interesting enjoyable".split()
N_ADJ="bad boring dull awful predictable tedious stupid annoying pointless forgettable".split()
S="film movie story script acting".split()
def templ():
    d={k:[] for k in("neg_pos","neg_neg","aff_pos","aff_neg")}
    T=[("the {s} is not {a} .","the {s} is {a} ."),("the {s} is n't {a} at all .","the {s} is really {a} after all ."),
       ("the {s} is never {a} .","the {s} is always {a} ."),("there is nothing {a} about this {s} .","there is something {a} about this {s} .")]
    for s in S:
        for (n,a_) in T:
            for a in P_ADJ: d["neg_pos"].append((n.format(s=s,a=a),0)); d["aff_pos"].append((a_.format(s=s,a=a),1))
            for a in N_ADJ: d["neg_neg"].append((n.format(s=s,a=a),1)); d["aff_neg"].append((a_.format(s=s,a=a),0))
    return d
NAT_NEG=[ # natural review-like sentences containing a negation
("not a bad way to spend an evening .",1),("it 's not perfect , but it is a whole lot of fun .",1),
("you wo n't be disappointed by this warm and witty tale .",1),("the director never lets the tension sag .",1),
("a thriller without a single wasted scene .",1),("i could n't stop smiling .",1),("you do n't want it to end .",1),
("there is n't a dull moment in the whole picture .",1),("no one who loves the genre should miss it .",1),
("it never talks down to its audience .",1),("not since the early classics has a western felt this alive .",1),
("nothing here feels forced or false .",1),("the picture does n't cheat on its hard questions .",1),
("he never resorts to easy sentiment .",1),("the romance works without ever becoming sappy .",1),
("it may not be a masterpiece , but it 's a delight .",1),("you can not help but be moved .",1),
("this is no ordinary war movie .",1),("no cheap tricks , just honest storytelling .",1),
("it does n't have to shout to make its point .",1),("you need not know the band to love the film .",1),
("the jokes never get old .",1),("she has never been better .",1),("it 's hard not to like this scruffy comedy .",1),
("a family film that does n't insult adults .",1),("not once does the energy flag .",1),
("the plot is nothing new , but the cast makes it sparkle .",1),("neither preachy nor dull .",1),
("it wo n't change your life , but you 'll leave happy .",1),("the long running time is barely noticeable .",1),
("a tragedy told without self-pity .",1),("i did not expect to enjoy it this much .",1),
("a quiet movie that will not leave your head for days .",1),("there 's no denying its power .",1),
("the sequel does n't disappoint .",1),("not only funny but surprisingly tender .",1),
("it is never less than engaging .",1),("no film this year has more heart .",1),
("a mystery that does n't spell everything out , and is richer for it .",1),("nobody does slow-burning menace better .",1),
("not a good sign when the trailer is better than the film .",0),("the jokes do n't land .",0),
("it never comes to life .",0),("there 's no reason to care about any of these people .",0),
("the script does n't give the actors anything to do .",0),("not even the talented lead can save this one .",0),
("nothing about the romance is believable .",0),("a comedy without laughs .",0),("it is not worth the price of a ticket .",0),
("the film has no heart .",0),("the two stars have no chemistry .",0),("you wo n't care who did it .",0),
("it 's not funny , and it 's not smart .",0),("the story never finds its footing .",0),
("i could n't wait for it to be over .",0),("the movie does n't know what it wants to be .",0),
("hardly a moment rings true .",0),("there is barely enough plot for a short .",0),
("the ending does not make sense .",0),("good intentions are not enough .",0),
("beautiful to look at , but it never engages .",0),("the cast is fine , but the material does n't deserve them .",0),
("never as clever as it thinks it is .",0),("neither funny nor scary .",0),("none of it adds up .",0),
("nobody seems to be having any fun .",0),("it 's not the great adventure it could have been .",0),
("the actors try hard , but the words are not there .",0),("no amount of style can hide the empty center .",0),
("the film is n't nearly as charming as its star .",0),("you 've seen it before , and it was n't better then .",0),
("this is not the moving drama the poster promises .",0),("the characters never feel like real people .",0),
("it does n't work as comedy or as drama .",0),("a remake that had no need to exist .",0),
("not much of a story , and not much fun either .",0),("the laughs do not come often enough .",0),
("there is nothing fresh or exciting in it .",0),("the film can not decide on a tone .",0),
("it looks expensive but has nothing to say .",0)]
NAT_AFF=[
("a warm , funny and deeply human film .",1),("the performances are superb across the board .",1),
("an exciting ride from start to finish .",1),("smart writing and a terrific cast lift the story .",1),
("it 's a small gem that deserves a wide audience .",1),("the photography is gorgeous and the score is haunting .",1),
("a bleak but brilliant portrait of grief .",1),("silly , messy and enormously entertaining .",1),
("the director turns a grim subject into gripping drama .",1),("a welcome return to form .",1),
("dark , disturbing and impossible to forget .",1),("one of the best comedies of the year .",1),
("it takes a tired formula and makes it feel new .",1),("a sad story told with grace and humor .",1),
("the film earns its tears .",1),("a thoughtful study of guilt and loss .",1),("fans will have a blast .",1),
("the lead gives a fearless , touching performance .",1),("quirky , sweet and full of surprises .",1),
("an unusually honest look at failure .",1),
("a lazy , noisy mess of a movie .",0),("the plot is thin and the dialogue is worse .",0),
("two hours of my life wasted .",0),("it plods along to a silly conclusion .",0),
("the jokes are stale and the pacing is dreadful .",0),("a talented cast trapped in a terrible script .",0),
("the film collapses under its own weight .",0),("loud , ugly and far too long .",0),
("an overwrought melodrama that tests your patience .",0),("the good scenes are buried in clichés .",0),
("it should have gone straight to video .",0),("a shallow story dressed up in pretty pictures .",0),
("the sequel is a pale copy of the first film .",0),("watching it feels like homework .",0),
("the humor is crude and the ending is a cheat .",0),("too many subplots and too little sense .",0),
("a promising idea gets a clumsy treatment .",0),("the hero is as flat as cardboard .",0),
("it wants to be shocking but is merely dull .",0),("an empty exercise in style .",0)]
