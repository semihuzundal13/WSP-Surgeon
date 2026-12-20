"""Surgeon: targeted fc2 readout surgery on Shirt (class 6).

Modifies 4 parameters in fc2 (0.0071% of the network):
- fc2.weight[6, 35] += 0.20 : reduces excessive negative Shirt weight on fc1.unit 35
  (a vertical center-placket / deep-neckline detector).
- fc2.weight[6, 52] += 0.14 : strengthens positive Shirt weight on fc1.unit 52
  (the most Shirt-selective fc1 unit, positive on Shirt and negative on all four
  confuser classes: T-shirt/top, Pullover, Dress, Coat).
- fc2.weight[6, 9]  -= 0.12 : suppresses Shirt logit on fc1.unit 9
  (a solid-front, non-placket upper-body detector active on T-shirts, Pullovers,
  Dresses, and Coats).
- fc2.bias[6]       -= 0.10 : offsets the net positive mean shift from the three
  weight edits so non-Shirt classes are not lowered.
"""


def edit(model):
    model.fc2.weight[6, 35] += 0.20
    model.fc2.weight[6, 52] += 0.14
    model.fc2.weight[6, 9] -= 0.12
    model.fc2.bias[6] -= 0.10
