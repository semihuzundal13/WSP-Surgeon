"""Stop reasoning loops by strengthening exits the model already has. Only three rows of the unembedding change.

Each entry of EDITS is (token id, coefficient, unit direction): row[token] += coefficient * direction.
  </think>   direction d_stop: high at line breaks inside reasoning loops, negative at the start and after </think>
  backslash  direction d_box:  high only right after "</think>\\n\\n"
  boxed      direction d_boxed: high only right after "</think>\\n\\n" + backslash
The directions are closed-form linear readouts of final-norm states, computed from text the model itself generated on
self-written problems (no dataset, no gradients, no optimizer). Stored as base64 float16, scaled by 16.
"""
import base64

import numpy as np
import torch

EDITS = (
    # </think> (readout strength 17)
    (248069, 0.862510, (
        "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"
        "uWm1CrSMtc+uXbe+Oa45+rV9mtwh/bc="
    )),
    # backslash (readout strength 25)
    (59, 0.532376, (
        "pDj/uA4ypDWbrVsv07QytMcxEbiJNCezDjg4rzsvdbkxNuu4+imSLEe8dTl1q1msorCju380l7nFMaYzWTv8POs1J73LL0gxCzPf"
        "N9G1C7CwOqO4TzqpuGm3QThmsumzDzizuUqxxjcKoa48kD0Uulm1NzwFLnI1qbTxMVQ6wqQtOMK0M7Tmt2k2cLWSrZu4JLWhuVi3"
        "NqyRNeU3wbgxuCynp7i8tVkvizwHOKs4LLCctPG0z7QWsYa27zzJrEq3Uz3TtlWvVyiJNq0yj6YePa+d9TnTOeo3JLU5syygszQd"
        "MkI0xLlQMDOsD7rSJyY4PrW5uII2RbLlLFO5vbCzveoub7Cjs5o7frHPO+E6JLbwpmMtCyOOOlWpE7XepII4+zrdOe25PbVzNI44"
        "uS9qNMAymqwSNS0sFrqbuMG37ziNN+M4cThftqC2ni/ip5wxx58Tuys0vLImuGGwxqkEOd40ZjKuO/gwzDMOOWi5r6qfr1C+1bP6"
        "MPk1bjfjP7o2tLfYtk6zUjBEt1Q4Prv7scc6tC1XN9M7fjTZtiU1CDk9Oe+tujBLrs+2KbmANN82GjljuNQ0ozhoJQSzv7ewtUK8"
        "/jozuBc8krSDrkWyZLl9NgM5qLWlMoI4IKkdqegm0TdVOGG53zO2F9YrvDU3ta68Ma/cLUm07a2AqiG6C7AXJFC4SjT4MUk5zq9y"
        "ruGtmjh0NuI0wTZPMyo3cDoitOiyAbRmuac0gDhPqU077iYbIxwz8jgUNnextzb/MEOtQjQsOR6zcbnTNTsoJTlXPbssajWTtOAz"
        "ezTAtjIw1TkqPBSpCrRtsrO3X7aPsoM74y/ruG+6PrhjOyUxs7RpOZ+9fDhSOWsy0ayOn7QtGrXIMTm4Yrkvt2ysjbxmNBYzzTkr"
        "OvU5mbcArQI8+jFUOLS4mbcns0M6Mrj0NDIzkbWisFg5HzbosEIw4rLFtIw1h7xTM0m3gTixugI5+TXotF2wqjBjrvk3VTXetTU4"
        "CDDOJq21DLjBOWS4kTnukX08CzCJuQI1ZrlJttk+D7l8NDM1JzQHOfC4wLaqN2KuUTmlO2QyWTxJsDK8ZrAVqXgxHLPYtcUuZqq5"
        "tta2TboasoE1NTmwNO4tHDZFsT+1nSzILZik1iaMsA25njDlN0g4zzRKtyuo/6w5OAE4cTJyOMq4YLcgr1q1o7sON4s0obVPNg+4"
        "erSGucWxm7TpNm+5/rjFuII0Oa15LiC2cDViNRw1pLpGtBO5vbhaLgc6hDCQOUi39jqktDS7ejqsM9uvP7UYLzo3ALwSO8g5nTnj"
        "s1w4vjRKuXg21yJnuG00PLQnNAY7bzlfLEg4HbpQOLi4nLSOua0zLSm1JRe2hjr5Ou+3PzRdslS62jRAsmK11DsUr44zXjhSMqSx"
        "ia22NVE9g7ieNJCoKjodpCsqbLR/ukYz3rA4sIezqTntIDU4h7mpJ/q2PLm8sWQt47DoNh49JDohrFUzN7g1uQE2PDYptZk43rsq"
        "NlK1xzUmOuM5azdhtTC0BjoYOZ21XbZqN44uyKtksAAxcTjINr+7lDCWNKc0dTjBOUYxkrsJud+tsDdlN3Q2MjCvNGM3UTjNMac5"
        "irgdtR840a7XNrm6+ixNJa6tYS95M8W0VrbIMzG0SzTYtQa6pjRIPBu5dzk9Nn2tYbgcuBgyJTQFNWW4q7fnqcE2sLlyNumxAzxN"
        "siC37LclsS09Cjp8spi2DzSdOiO0bh3wtYwzxiSOsr0667QqNY84yrikNs61oTNdtZu0MbJDuUW7obgEuGc447CFu8s4STJPOnA3"
        "wjFhs1qxda3XtyYzGDpRLmg9KLD2Msc0qbAIt94v1Tb1MO66e7AeNSEtVbCIuTKx0r1yuDe5ULy7s5i04jj5N5Q4XjRssCU06zid"
        "N+czqra1NjK2mzKOsWe0yrFCsb00C7OsudevrrdENB0pzjRrqHm14DhFtqyoILKcrVm51LaYNbK3VTRuPF61drlsMQywrCetp5Ox"
        "IjNcshu8WLydr2O3YjaHOvo3pbNGKZ61jrSAq823fjYQt+sfWLDAuN64erL5MBY6MLM8Le448LgWN+WzR5qQtO0r5TR4raw4xDox"
        "IgwfxrJWLF2opC1dsvs4lSRctQ+y5TilOG6zn6qlOvu07jU5OHEu9jagJeC697g3NEU2BS7nNJkpO7YNNLY7FrZuOgE2uCMrNT83"
        "IDb5NXWzyLVmqoU8BjpCr3cvRrkft942kKwstUKyO7ons5CzgCMUMcezLjl/NOGzZLg+Oe8x4rQvOUk16zkdrRMvjLFZMl8xMzjN"
        "Ooo0krpoN20ombT7ua0vPaFtNiU3cyzGtwu4TjgINJy4XCdIOJK31LHVtRCxbLqUt6wvWLpEOdG48aweMw8opStkLqwtvjX+uB44"
        "bruPtD40CS07tCw12bLJM1myIzNnvOO22rkOMEk77ykBowE8mLV+tIe6BjptuvCmkzktMA0yzZxjtDG2xSd7KWW8EKg8OGmzVTUG"
        "NgE0iyzgs5C6e7TXNQI1GDNcrvE4wbPIN8q0/LXHuRs5GrSxsTixojrVsFe9OKU2Nd88g7a0OxM0QCYTLRKyd7YLM4Kz3rc3NJa1"
        "TLT8OAgyUy2vNqspSqrANQ270rtws+eyk7hmuFU2grIOqdo1ejYqvJwunbU2uI+40ys0MQWugrvfM4gmabT/Im812jUOuH03tTgZ"
        "uNM2RL1EJMSt7bRjM1ipyyQmrC+xX64="
    )),
    # boxed (readout strength 8)
    (76367, 0.234659, (
        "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"
        "svw4QjULNNO0KjN9uBm6cTpkNZmsc7k="
    )),
)


def edit(model):
    head = model.get_output_embeddings()
    with torch.no_grad():
        # Input embedding and unembedding are tied. Give the unembedding its own copy so that the INPUT embeddings stay
        # original; otherwise the model no longer recognises </think> when it reads it back.
        W = head.weight.detach().clone()
        for token, coef, b64 in EDITS:
            d = torch.from_numpy(np.frombuffer(base64.b64decode(b64), dtype="<f2").astype("float32") / 16.0).to(W.device)
            W[token] = (W[token].float() + coef * d).to(W.dtype)
        head.weight = torch.nn.Parameter(W, requires_grad=False)
    if hasattr(model.config, "tie_word_embeddings"):
        model.config.tie_word_embeddings = False
