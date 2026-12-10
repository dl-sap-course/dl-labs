# Predictions: The optimiser chooses the solution

Names: ______________________________          Date: ______________

Write each prediction **before** you run the part it belongs to, and hand the sheet in when your instructor asks for it. A prediction is not marked right or wrong. A short reason is worth more than a lucky guess; "I do not know, because ..." is a valid answer.

## Part 1. Which solution? (38 min)

**1.** which run will be best on new data?

Choose: descent from zero / descent from a random start / Adam from zero / all three equally good

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

**2.** which of the two will end at the smallest solution?

Choose: both / only momentum / only the one with a learning rate per weight / neither

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

**3.** where does stochastic descent from zero end?

Choose: at the smallest solution, like descent from zero / at another exact solution / it does not fit exactly

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

## Part 2. Learning rate and curvature (15 min)

**4.** with η = 0.5 the limit is 4, and the sharpness starts at about 4.6, above it. Does training diverge, as in the valley?

Choose: it diverges / it trains anyway

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

## Part 3. Bigger models (15 min)

**5.** with `--noise 0`, will the peak at 100 features remain?

Choose: it disappears / a peak remains at 100 features / the peak moves elsewhere

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

**6.** with 200 training points instead of 100, and the usual noise, will the test error at 3,000 features be lower or higher?

Choose: lower with 200 points / about the same / higher with 200 points

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

**7.** what happens to the curve near the peak?

Choose: the peak stays as high / the peak is lower or gone / the peak moves

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

## Part 4. Training after the fit (15 min)

**8.** what does the test accuracy do from step 200 to step 5,000? (Chance is 1 in 53, about 2%.)

Choose: stays near chance / rises together with training / rises late, long after training fits / rises then falls

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

**9.** with your value of D, at which step will test accuracy pass 95%? Your run with weight decay 1 passed it at the step in its table; a larger D pulls harder towards small weights, a smaller one less. Write 0 for never.

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

## Part 5. More than one objective (15 min)

**10.** with one shared unit and equal weights, will both tasks be learned half-well?

Choose: both half-well / one learned, one ignored / both well / neither

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

**11.** with one unit and equal weights, what will the network learn now?

Choose: both half-well / task 1 only / task 2 only / neither

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

## Part 6. Do small batches generalise better? (15 min)

**12.** batch 256 at learning rate 0.1, with the same number of updates as batch 16: what test accuracy will it reach?

Choose: about 84%, as in the table / about 90%, like batch 16 / clearly above batch 16

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

## Coding challenge: a direction for two tasks (optional, about 60 min)

**13.** which checks will the plain average fail?

Choose: never against either task / moves when the tasks agree / the same as PCGrad / none

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

## Afterwards

Which prediction was furthest from what happened? What did you believe that turned out to be wrong?

______________________________________________________________________________
