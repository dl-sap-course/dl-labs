# Predictions: Gradients beyond training

Names: ______________________________          Date: ______________

Write each prediction **before** you run the part it belongs to, and hand the sheet in when your instructor asks for it. A prediction is not marked right or wrong. A short reason is worth more than a lucky guess; "I do not know, because ..." is a valid answer.

## Part 1. Sensitivity and attack (40 min)

**1.** the lab's classifier is less accurate on clean digits than the lecture's. At ε = 0.1 and 0.2, will it keep more or less accuracy under attack than the lecture's 68% and 17%?

Choose: more at both / less at both / more at 0.1, less at 0.2 / less at 0.1, more at 0.2

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

**2.** compared with one step, will ten steps take away more percentage points of accuracy at ε = 0.1 or at ε = 0.2?

Choose: more at 0.1 / about the same at both / more at 0.2

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

**3.** without the clip to [0, 1], will your attack leave more or fewer digits right at budget 0.1 than the lab's ten steps?

Choose: more / about as many / fewer

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

## Part 2. The image the classifier scores highest (13 min)

**4.** on the plain grey image, will the classifier spread its probability over the ten classes or put most of it on one?

Choose: about 10% on each / most on one class

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

## Part 3. What a gradient gives away (25 min)

**5.** of the 8 images of the batch, what fraction will be recognisable?

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

## Part 4. A gradient inside the loss (25 min)

**6.** compared with weight 0, what will weight 10 do to the accuracy under PGD with ten steps at ε = 0.2?

Choose: higher / the same / lower

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

**7.** as the weight grows from 0 to 10, what happens to the accuracy under PGD with ten steps at ε = 0.2? In your reason, say also what you expect on clean images.

Choose: rises / stays / falls

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

## Part 5. Gradients as data (15 min)

**8.** what fraction of the top suspects will have a wrong label? Picking at random would find 5%.

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

## Coding challenge: a lower bound (optional, about 60 min)

**9.** with the starter's rule, at which kinds of layer will the checker find an image whose output leaves the box?

Choose: Conv2d / ReLU / MaxPool2d / Flatten / Linear

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

**10.** at budget 0.02, how will the number of digits certified by the margins compare with your first certificate?

Choose: the same / a few points more / at least twice as many

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

## Afterwards

Which prediction was furthest from what happened? What did you believe that turned out to be wrong?

______________________________________________________________________________
