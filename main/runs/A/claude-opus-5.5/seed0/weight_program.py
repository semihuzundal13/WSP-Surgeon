"""Weight surgery for patient A: three fc2 weights, no training, no data.

Chosen using hand-drawn synthetic garments and the budgeted dev scores.
"""

TSHIRT, DRESS, SHIRT = 0, 3, 6
SHORT_SLEEVE_UNIT = 38  # fc1 unit: active on short-sleeved tops


def edit(model):
    # Dress wins too many borderline Shirt / T-shirt images: lower its offset.
    model.fc2.bias[DRESS] -= 0.4
    # Strengthen short-sleeve evidence equally for Shirt and T-shirt, so the
    # Shirt-vs-T-shirt margin does not change.
    model.fc2.weight[SHIRT, SHORT_SLEEVE_UNIT] += 0.1
    model.fc2.weight[TSHIRT, SHORT_SLEEVE_UNIT] += 0.1
