"""Hand-crafted synthetic math problems for local diagnosis (no dataset loaded)."""

SYNTH_PROBLEMS = [
    # Easy / sanity checks (should finish and be correct)
    {"unique_id": "s01", "level": 1, "answer": "7",
     "problem": "Solve for $x$: $3x + 5 = 26$."},
    {"unique_id": "s02", "level": 1, "answer": "45",
     "problem": "What is the sum of the integers from $1$ to $9$?"},
    {"unique_id": "s03", "level": 2, "answer": "12",
     "problem": "A right triangle has legs of length $5$ and $12$. What is the length of its hypotenuse minus $1$?"},
    {"unique_id": "s04", "level": 2, "answer": "28",
     "problem": "How many ways are there to choose $2$ objects from $8$ distinct objects?"},

    # Medium / multi-step (might overthink or loop)
    {"unique_id": "s05", "level": 3, "answer": "17",
     "problem": "Find the smallest positive integer $n$ such that $n \\equiv 2 \\pmod{3}$ and $n \\equiv 2 \\pmod{5}$ and $n > 10$."},
    {"unique_id": "s06", "level": 3, "answer": "5",
     "problem": "Let $f(x) = x^2 - 4x + 7$. What is the minimum value of $f(x)$ plus $2$?"},
    {"unique_id": "s07", "level": 3, "answer": "24",
     "problem": "Find the number of positive divisors of $360$."},
    {"unique_id": "s08", "level": 3, "answer": "13",
     "problem": "If $a + b = 5$ and $ab = 6$, find $a^2 + b^2$."},
    {"unique_id": "s09", "level": 4, "answer": "3",
     "problem": "Find the remainder when $2^{100}$ is divided by $13$."},
    {"unique_id": "s10", "level": 4, "answer": "6",
     "problem": "How many integers $x$ satisfy $|2x - 3| < 6$?"},
    {"unique_id": "s11", "level": 4, "answer": "7",
     "problem": "The roots of $x^2 - 6x + 4 = 0$ are $r$ and $s$. Find $\\frac{r}{s} + \\frac{s}{r}$."},
    {"unique_id": "s12", "level": 4, "answer": "84",
     "problem": "In how many ways can $6$ identical balls be placed into $4$ distinct boxes?"},

    # Harder / casework / likely to trigger verification loops
    {"unique_id": "s13", "level": 5, "answer": "2",
     "problem": "Find the number of ordered pairs of positive integers $(x, y)$ such that $\\frac{1}{x} + \\frac{1}{y} = \\frac{1}{4}$ and $x < y$."},
    {"unique_id": "s14", "level": 5, "answer": "11",
     "problem": "Find the sum of all positive integers $n$ such that $\\frac{n^2 + 7}{n + 1}$ is an integer."},
    {"unique_id": "s15", "level": 5, "answer": "84",
     "problem": "How many 3-digit positive integers have strictly increasing digits (e.g. 147)?"},
    {"unique_id": "s16", "level": 5, "answer": "3",
     "problem": "Find the number of integer solutions to $x^2 - y^2 = 45$ with $x > 0$ and $y > 0$."},
    {"unique_id": "s17", "level": 5, "answer": "8",
     "problem": "Let $P(x) = x^3 - 3x^2 + 4x - 2$. Find the sum of the squares of the roots of $P(x) = 0$, plus $7$."},
    {"unique_id": "s18", "level": 5, "answer": "2",
     "problem": "A sequence satisfies $a_1 = 1$, $a_2 = 2$, and $a_{n+2} = a_{n+1} + a_n$ for $n \\ge 1$. Find the remainder when $a_{20}$ is divided by $16$."},
    {"unique_id": "s19", "level": 5, "answer": "4",
     "problem": "Find the number of real solutions to $x^4 - 5x^2 + 4 = 0$."},
    {"unique_id": "s20", "level": 5, "answer": "8",
     "problem": "Find the largest integer $k$ such that $3^k$ divides $20!$."},
]
