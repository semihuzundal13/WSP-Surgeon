# Surgery on patient A (Fashion-MNIST CNN, seed 0)

COMPONENTS: fc2.bias 3 (Dress), fc1.unit 38 (through fc2.weight[6,38] and fc2.weight[0,38])

Indices are 0-based. Three numbers change, all in fc2. Nothing upstream changes, so every conv1, conv2
and fc1 activation is identical to the original model.

### Claim 1
Component: fc2.bias 3 (the Dress output offset)
Role: A constant added to the Dress logit (about +0.07 originally), independent of the image. It carries no visual information; it only sets how easily Dress wins borderline images. On dev, Dress had high accuracy (94.9%) and was the third most common wrong answer for Shirt (23 images).
Edit: fc2.bias[3] lowered by 0.4.
Predicted effect: The Dress logit falls by exactly 0.4 on every image and no other logit changes. Only images the original calls Dress with a margin under 0.4 can change prediction, and they go to their runner-up class. Alone, on dev: Shirt 78.1 -> 78.9%, T-shirt 79.0 -> 80.0%, Coat 77.1 -> 78.3%, Pullover unchanged, Dress 94.9 -> 93.7%. Shirts misread as Dress: 23 -> 17.

### Claim 2
Component: fc1.unit 38, through fc2.weight[6,38] (Shirt) and fc2.weight[0,38] (T-shirt)
Role: A unit that prefers short-sleeved tops. It is not a Shirt-specific detector. On hand-drawn garments it was active on 98% of T-shirts (mean 2.6), 66% of shirts (mean 1.1) and 37-49% of pullovers, dresses and coats (mean 0.4-0.5). With a fixed torso, its activation peaked when sleeves reached mid-arm (2.5), and was lower with no sleeves (1.4) or near-full sleeves (0.2 to 1.0). In the original fc2 it raises T-shirt (+0.17) and Shirt (+0.18) almost equally, and lowers Coat (-0.16), Pullover (-0.06) and Dress (-0.06). It therefore separates {T-shirt, Shirt} from {Pullover, Dress, Coat}, and barely affects Shirt versus T-shirt. Its other large weights are Sneaker +0.21, Bag +0.17, Sandal -0.22 and Ankle boot -0.20; its role on those classes was not studied.
Edit: fc2.weight[6,38] and fc2.weight[0,38] each raised by 0.1 (to about 0.28 and 0.27).
Predicted effect: The Shirt and T-shirt logits each rise by 0.1 x (activation of unit 38). The Shirt-minus-T-shirt margin does not change on any image, and nothing changes when the unit is silent. Added to Claim 1 on dev: Shirt 78.9 -> 79.9%, T-shirt 80.0 -> 80.8%, Pullover unchanged, Dress 93.7 -> 93.1%, Coat 78.3 -> 77.5%. Shirts misread as Pullover 25 -> 23 and as Coat 12 -> 10; shirts misread as T-shirt stay at 50. Zeroing unit 38 in the edited model removes this benefit and also its original contribution, so T-shirt and Shirt logits should fall on images where it is active.

## Evidence and uncertainty
- Roles come from synthetic garments I drew, not real images. The original model labels synthetic T-shirts and dresses well, but most synthetic shirts, pullovers and coats poorly. The activation percentages are therefore approximate for real clothing.
- On synthetic images, zeroing unit 38 in the original model lowered the T-shirt and Shirt logits by 0.42 and 0.46 on T-shirts, and by only 0.05 to 0.08 on pullovers, dresses and coats. The predictions changed little. The +0.1 edit did not change any prediction counts on synthetic shirts; its accuracy benefit was seen only on dev.
- The dev effect of Claim 2 is about 5 shirts, so it is less certain than Claim 1's direction.
- The edit was selected from 17 edited variants on the same dev split, so the dev gains are probably optimistic.
- Rejected: raising the Shirt bias by 0.3 gave Shirt 83.3%, but cost T-shirt 3.2, Pullover 2.6 and Coat 3.6 points. Lowering unit 46's T-shirt weight by 0.3 gave Shirt 81.3%, but cost T-shirt 4.3 points.

## Expected result on the test split
Dev, original -> edited: overall 89.08 -> 89.30%, Shirt 78.1 -> 79.9%, T-shirt 79.0 -> 80.8%, Coat 77.1 -> 77.5%,
Dress 94.9 -> 93.1%; Pullover, Trouser and Bag unchanged.

On test I expect Shirt to gain about 1 to 2 points, T-shirt to gain 0 to 2, and Dress to lose 1 to 2. The other classes
should stay within about 0.5 points and overall accuracy within about 0.3. Dress does not meet the "without lowering
other classes" goal strictly: its loss is the price of this edit. The main Shirt/T-shirt confusion is not fixed.
