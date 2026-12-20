"""Self-written long, mixed-tone sentences. Even index = selection, odd index = held out (within each label)."""
NEG0="""the costumes are gorgeous and the score swells in all the right places , but the film never gives us a single person worth caring about .
despite a talented ensemble and some handsome scenery , the story does n't add up to much more than a pleasant nap .
it has the energy of a great caper and the charm of a fine cast , yet it never figures out what to do with either .
the young star is charismatic and the songs are catchy , but neither can disguise how thin the whole enterprise is .
while the director clearly loves these characters , he never manages to explain why anyone else should .
a film with ambition , intelligence and a sense of history that simply does not know how to entertain .
the premise is clever enough for a brilliant short , but not nearly rich enough to fill two hours .
so pleased with its own cleverness that it does n't notice the audience has left the room .
it wants to be a stirring tale of courage and friendship , but there is no courage in the writing .
the action is slick and the stunts are impressive , though not one of them makes us feel any danger .
for all its visual splendor , the epic never finds a beating heart beneath the digital armor .
an earnest and well-meaning drama that , sadly , has nothing new to tell us about love or war .
the veteran actor gives it his all , but even he ca n't make these speeches sound like human conversation .
you will admire the craft , you will respect the effort , and you will not remember any of it by morning .
there are a few inspired gags in the first ten minutes and then no more until the credits .
it 's the kind of feel-good comedy that forgets to be funny and does n't make you feel particularly good .
the film boasts beautiful locations , lovely people and lush music , and not an ounce of passion .
the director has made wonderful movies before , which is why it is so sad that this is n't one of them .
what could have been a fascinating look at fame turns out to be a lecture that never ends .
only the most devoted fans , the ones who love everything the band does , wo n't be checking their watches .
the filmmakers obviously care about the issue , but caring is not the same as having something to say .
fun for about fifteen minutes , after which you realize the one joke is not going to get any better .
sweet , sincere and good-natured , but not , i am sorry to say , the least bit interesting .
a thriller that is supposed to be smart but does n't trust its viewers to follow the simplest clue .
the special effects are dazzling , but no amount of dazzle can replace a story that makes sense .
it 's respectful and handsomely mounted , and it never once surprises , delights or provokes .
the two leads are terrific actors , but you would never know it from the lines they are given here .
a love story between two attractive people who do not seem to like each other very much .
the original was witty , fresh and moving ; the remake is none of those things .
it aims for the magic of classic fairy tales and does n't come within a mile of it .
if you enjoy loud noises and shiny cars you may be amused , but there is no movie here .
though it strives for wisdom and warmth , the script never rises above greeting card poetry .
the kind of prestige picture that wins awards and that nobody ever wants to watch twice .
not without its charms , but those charms are buried under an hour of tedious exposition .
it is hard to imagine anyone who loved the novel not being let down by this timid adaptation .
the cast seems to be having a wonderful time , which is more than can be said for those of us who were not invited .""".split("\n")
NEG1="""the plot does n't always make sense and the budget is clearly tiny , but the film has more life than a dozen blockbusters .
it 's not a comfortable film to watch , and it offers no easy answers , but it will haunt you for weeks .
though the pace is slow and nothing much seems to happen , the film builds to a quietly shattering end .
you do n't have to care about chess , or even know the rules , to be swept up in this exciting story .
the movie does n't pretend that grief can be cured , and that honesty is what makes it so moving .
a grim tale of crime and poverty that never loses sight of the humanity of its characters .
it may not break any new ground , but it covers the old ground with such style and wit that you wo n't mind .
no one would call it subtle , but the laughs are big , the cast is game and the time flies .
the characters are not always likable , but they are always real , and we come to care for them deeply .
despite a title that promises nothing but cheap thrills , this is a smart and surprisingly tender film .
not every joke works , but enough of them do to make this one of the season 's happiest surprises .
the violence is hard to take , but it is never gratuitous , and the film earns every wince .
without big stars or fancy effects , the director creates a world that feels richer than most epics .
what might have been a depressing story of illness is never less than funny , angry and alive .
it is a sad film , a strange film , and a film i would n't have missed for anything .
the film does n't judge its troubled hero , it simply watches him with patience and compassion .
you may think you have seen this story before , but you have never seen it told with such fury and grace .
there is n't a weak link in the cast , and the ending delivers a punch you will not see coming .
the script is full of silly coincidences , but the stars are so charming that i did not care .
it does n't all hang together , but when it works there is nothing else like it on screen .
an unflinching look at addiction that never preaches and never lets its audience off the hook .
a horror film that knows the scariest things are those we do not see .
it 's messy , loud and far from perfect , and i would not change a frame of it .
the director never mocks these lonely misfits , and neither will anyone who spends two hours with them .
though not as fresh as the first film , the sequel still offers plenty of wit and excitement .
the story of a failed boxer does not sound like much fun , yet it is the most joyful film of the year .
it never reaches for easy tears , which is exactly why you will need a handkerchief .
a tense and intelligent drama that does n't waste a word and does n't let you look away .
even if you do n't like musicals , the sheer joy of this one is impossible to resist .
the subject is bleak , the winter is endless and no one gets what they want , and still the film glows .
nobody in this gripping thriller is quite what they seem , and no scene goes where you expect .
it has flaws , but a lack of courage is not one of them , and the final hour is extraordinary .
the dialogue is n't always polished , but the young actors bring it to life with real feeling .
a film that does not need a villain , because time and memory are dangerous enough .
this is not a film for the impatient , but those who stay with it will be richly rewarded .
i did n't think another film about the war could surprise me , but this one did , and beautifully .""".split("\n")
POS0="""the film is full of pretty images and famous faces , but it plays like a very long commercial .
a great cast , a great director and a great title , all in search of a decent script .
it begins as a sharp satire and ends as the very kind of sentimental mush it set out to mock .
the star is as charming as ever , but the movie around her is stale , strained and badly edited .
the film looks beautiful , sounds beautiful and is about as exciting as watching snow melt .
a noble effort undone by clumsy symbolism and a lead performance that belongs in a school play .
fans of the book will be puzzled , and everyone else will be asleep .
a few good laughs are scattered through an otherwise tired and mean-spirited comedy .
for a movie about passion it is remarkably cold , and for a movie about genius it is remarkably dim .
the ideas are big , the ambitions are bigger , and the result is a pompous muddle .
it is supposed to be a thrill ride , but it feels more like being stuck in traffic .
the director 's eye for color is wasted on a plot that a child could have improved .""".split("\n")
POS1="""a dark and often painful film that rewards its audience with moments of astonishing beauty .
the plot is ridiculous , the villain is a cartoon , and the whole thing is a total blast .
it is slow , sad and strange , and it is also one of the most rewarding films of the year .
the film stares into the ugliest corners of war and comes back with something like hope .
an old-fashioned weepie made with such skill that even cynics will reach for a tissue .
a rough and angry little movie with a performance at its center that burns the screen .
the jokes are dumb , the costumes are worse , and i laughed from beginning to end .
it turns a story of loss and failure into a celebration of stubborn human kindness .
despite some awkward moments , the film is a smart , sexy and satisfying romance .
a disturbing study of obsession , superbly acted and impossible to shake .
the film wanders a bit in the middle , but the final act is a knockout .
a tale of cruelty and revenge told with wit , elegance and a surprising amount of warmth .""".split("\n")
NEG=[(s.strip(),0) for s in NEG0]+[(s.strip(),1) for s in NEG1]
AFF=[(s.strip(),0) for s in POS0]+[(s.strip(),1) for s in POS1]
