# Predictions: Differentiate the program

Names: ______________________________          Date: ______________

Write each prediction **before** you run the part it belongs to, and hand the sheet in when your instructor asks for it. A prediction is not marked right or wrong. A short reason is worth more than a lucky guess; "I do not know, because ..." is a valid answer.

## Part 1. Run the simulator backwards (43 min)

**1.** gradient descent starts from the launch velocity `(3, 3)` and wants the ball at `(6, 2)` after 2 seconds. The gradient has to pass through 200 steps. Will it get there?

Choose: reaches the target / gets closer but stops short / does not get closer

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

**2.** how close will the recovered `g` and `c` be to the true ones?

Choose: exact / close, within the noise / far off

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

**3.** with no drag (`c = 0`), what will the gradient of where the ball ends with respect to the wind be?

Choose: zero / small but not zero / about as large as with drag

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

**4.** thrown at `(4.2, 7)`, the ball bounces once and ends below the target. Thrown a little harder upwards, will it miss by more or by less? Will the gradient say the same?

Choose: both say more / both say less / the curve says less, the gradient says more / the curve says more, the gradient says less

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

## Part 2. A picture made of 2D Gaussians (25 min)

**5.** how good can 50 Gaussians, 300 parameters, be? What will your number of Gaussians do with the picture?

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

**6.** of a Gaussian's 6 parameters, which matter most? If the centres cannot move, what PSNR will the fit reach?

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

**7.** the Gaussians were fitted to 64 x 64 pixels. Rendered on a grid four times finer, will they be closer to the true picture than the 64 x 64 pixels, enlarged? Than a small picture that takes as much storage as the Gaussians?

Choose: beats both / beats only the picture of equal storage / beats only the enlarged pixels / beats neither

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

## Part 4. Training on a physical law, without data (20 min)

**8.** the mass now swings 6 times in the same interval. The law is the same, only `w` is larger. What will the network return?

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

## Coding challenge: a renderer of your own (optional, about 60 min)

**9.** you add one disc with a hard edge, `(distance < radius).float()`, whose centre and radius are parameters. Which checks will it fail?

Choose: only the gradient check / only the 3 dB / both / neither

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

## Module M4. One equation, two roots (10 min)

**10.** draw the curve that this fit will return, on axes with both roots drawn.

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

**11.** which root will the network find? Will two seeds find the same one?

Choose: the same root on all three seeds / different roots on different seeds / neither root

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

**12.** at `x = 0.5`, what fraction of the samples will be on the positive root?

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

## Module M5. Gradients through chaos (25 min)

**13.** from the chaotic start, will the gradient after 20 s be about as large as after 10 s, about twice as large, or many times larger? Say in your reason what you expect from the regular start.

Choose: about as large / about twice as large / many times larger

Prediction: ________________________________________________________________

How sure (1 a guess, 5 certain): ____

Because: ___________________________________________________________________

What happened (fill in afterwards): _________________________________________

## Afterwards

Which prediction was furthest from what happened? What did you believe that turned out to be wrong?

______________________________________________________________________________
