# Predictions: Inductive bias with a single example

Names: ______________________________          Date: ______________

Write each prediction **before** you run the part it belongs to, and hand the sheet in when your instructor asks for it. A prediction is not marked right or wrong. A short reason is worth more than a lucky guess; "I do not know, because ..." is a valid answer.

## Part 1. Which part first? (15 min)

**1.** with this encoding, how much of the 16-period wave will be drawn at step 100, from 0 to 1? Compare with your plain network's row at step 100.

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

**2.** which of the two runs will learn the wave?

Choose: the plain network / the one with Fourier features / both / neither

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

## Part 2. Fit a picture (25 min)

**3.** what does a plain network produce for a picture with a sharp edge?

Choose: a sharp edge / a blurred edge / noise around the edge

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

**4.** at the largest scale, 80, what will the held-out pixels look like?

Choose: blurred, as at the smallest scale / close to the picture, as on the training pixels / speckled noise

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

## Part 3. Ask where it was never trained (12 min)

**5.** outside the square, will the picture continue, repeat, or show nothing meaningful?

Choose: the picture continues / a copy of the picture / nothing meaningful

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

**6.** with scale 10, will the quality between the pixels be higher or lower than with 30?

Choose: higher by more than 0.5 dB / within 0.5 dB / lower by more than 0.5 dB

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

## Part 5. A shape and its gradient (25 min)

**7.** given only points on the boundary, with distance 0, what will the network learn?

Choose: the true distance / zero everywhere / the right size with the wrong sign in places

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

**8.** with the eikonal regulariser of weight 0.1 as well, what will the output be?

Choose: a distance with a sign: below 0 on one side of the boundary, above on the other / a distance without a sign: above 0 on both sides / still near zero everywhere

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

## Afterwards

Which prediction was furthest from what happened? What did you believe that turned out to be wrong?

______________________________________________________________________________
