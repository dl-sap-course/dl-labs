# The optimiser chooses the solution

A network with more weights than training examples can usually fit the training data exactly, and in many different ways. This lab asks which of these solutions training returns, what in the training set-up decides it (the optimiser, the starting point, the learning rate, the regulariser, the weights of the terms in the loss), and how the solution returned behaves on new data.

![What the lab varies, part by part: where training starts, descent or Adam, the learning rate, the number of weights, training on after the fit, the weights of the loss terms, the batch size; each decides which fitting solution training returns, and so how it does on new data; Parts 1 to 5 use the whole training set at once, Part 6 one mini-batch per step](theory/figures/optimiser-map.svg)

Background and the standard names of everything used here are in the [theory note](theory/optimiser.md) (the *Theory* button on the page).

All commands start with `python -m dllabs.labs.optimiser.`


**If the session is 2 hours:** Warm-up (10 min), Part 1 (38), Part 2 (15), Part 3 (15), Part 4 (15), closing check (10). In class the cards marked **Extra** are skipped first, and a pair that finishes goes on to the next lab of the session. **Leave for later or for home:** Part 5 (more than one objective), Part 6 (batch size) and the coding challenge. The handout below is longer than one session on purpose.

## Warm-up (10 min)

### Where does descent stop?

<!-- block: by-hand id=warmup_guess fields="descent stops at, x; descent stops at, y" -->
The equation `x + 2y = 4` has infinitely many solutions: every point of a line. Gradient descent on the loss `(x + 2y - 4)^2` starts at `(0, 0)` and stops at the first point of the line it reaches. Which point?

![The line of solutions of x + 2y = 4, the start at (0, 0) and the direction of the first step, (1, 2)](theory/figures/optimiser-warmup.svg)

A clue: the gradient is `2 (x + 2y - 4) * (1, 2)`, a number times the fixed vector `(1, 2)`. So every step goes along `(1, 2)`, and descent only visits the points `t * (1, 2)`.

### Watch it

<!-- block: explore widget=descent_line after=warmup_guess -->
The figure runs that descent. Press **One step** a few times, then **Ten steps**.

<!-- block: discuss id=warmup after=warmup_guess -->
Tick *show the solution closest to the origin*. Is that where descent stopped? Could descent from `(0, 0)` have stopped anywhere else on the line?

Lecture 6 notes, §1.6 (the box at the end, *why the peak at the interpolation threshold?*), say the same in general: gradient descent started at zero on a linear least-squares problem ends at the [solution of smallest norm](theory/optimiser.md#minimum-norm-solution). Part 1 checks it with 100 unknowns, and asks what the lecture does not say: where a different start and a different optimiser end, and which of the solutions predicts new data best.

## Part 1. Which solution? (38 min)

### The problem

The warm-up's problem, made bigger: fewer equations than unknowns, now with the weights of a model as the unknowns.

| | Warm-up | Part 1 |
|---|---|---|
| Unknowns | 2: `x` and `y` | 100: the weights `w` |
| Equations | 1: `x + 2y = 4` | 20: one per training example |
| Exact solutions | a line | infinitely many, too many dimensions to draw |
| The question | where does descent stop? | which solution does each run return, and which predicts new data best? |

A linear model `y = w · x` with 100 weights is trained with the squared error on only **20 examples** of 100 random numbers each. The targets come from a rule we made up that uses 5 of the 100 inputs, so we can make 1,000 new examples to test on. Every step of training uses all 20 examples: [full-batch](theory/optimiser.md#gradient-descent-and-underdetermined-problems) training, as everywhere up to Part 6, which is about mini-batches.

![The data as a 20 by 100 table of inputs, times 100 unknown weights, equals 20 targets](theory/figures/optimiser-setup.svg)

### Why so many solutions?

<!-- block: explore widget=few_equations -->
A toy version to play with: two examples and three weights give two equations,

- `2 w_1 + w_2 - w_3 = 3`
- `w_1 - w_2 + 2 w_3 = 1`

Choose any value for `w_3`: the two equations then fix `w_1` and `w_2` (add them: `3 w_1 + w_3 = 4`). Move the slider and check the two sums.

Part 1's problem works the same way, only bigger: choose any values for 80 of the 100 weights, and the 20 equations fix the other 20. So infinitely many `w` fit all 20 training examples exactly.

### Three runs

<!-- block: predict-run -->
Each run trains for 5,000 steps, until its training loss is zero or very close to it:

- gradient descent starting from `w = 0`, as in the warm-up;
- gradient descent starting from random weights, far from zero;
- Adam starting from `w = 0`.

The table prints, for each run, the training loss, the size of `w` (its norm), its distance to the smallest `w` that fits, and the test error on the 1,000 new examples.

**Reason it out**, one step at a time:

<!-- steps -->
1. In the warm-up, the gradient was a number times `(1, 2)`, the coefficients of the equation. So every step moved along `(1, 2)`, and descent from zero met the line at its closest point.
2. Here each of the 20 examples is an equation with its own row of 100 coefficients. The gradient is a sum of 20 terms, one per row: every step of descent is a combination of those 20 rows.
3. Which of the three runs starts at zero and moves only along those rows? Which one starts somewhere else?
4. Adam divides each coordinate of the step by its own number. Is its step still a combination of the rows?
5. So do the three runs end at the same `w`? If not, the test error is what tells them apart.

- **Predict:** which run will be best on new data? <!-- predict: choice options="descent from zero; descent from a random start; Adam from zero; all three equally good" -->
- **Run:** `which_solution`
- **Look at:** the test error of each run next to the row "no training (all weights zero)", which predicts 0 for every input. Which runs beat it? Then the picture `weights.png`: the 100 weights each run found, under the weights of the rule that made the targets.

### Inside the 100 dimensions

<!-- block: explore widget=which_solution_split after=runs -->
Every `w` splits into two parts: the part along the 20 rows of the data, the only directions a step of descent can move, and the rest, 80 directions that no descent step touches. The figure draws the size of each part while the three runs train. All exact solutions share the same part along the rows, so they all lie on the green dashed line, and the smallest is where it meets the axis: the warm-up's picture again. Press **Play**.

<!-- block: discuss id=small after=runs -->
**Question:** the loss says nothing about the norm of the solution. Use the figure: which part of `w` did descent never change? Why did that bring one run to the [minimum-norm solution](theory/optimiser.md#minimum-norm-solution), and keep the random start far from it? What did Adam do differently?

### Code it: a rule of your own

<!-- block: implement id=my_rule file=my_lab/my_rule.py -->
**Write two update rules (20 min).** The figure of *Inside the 100 dimensions* showed why descent from zero ends at the smallest solution: every step is a multiple of the gradient, a combination of the 20 rows of the data, so the 80 other directions keep their starting value, zero. Does that hold for other optimisers? Write the rule yourself, in `my_lab/my_rule.py`, as a function `update(w, g, state, k)`. It receives the weights `w`, the gradient `g` of the training loss, a dictionary `state` that is kept from one step to the next, and the step number `k` (from 1), and returns the new weights. The checker runs your rule on Part 1's problem from zero for 5,000 steps and checks two things: that it fits the 20 equations, and that it ends within 0.01 of the smallest solution. It also prints how much of what your rule moved lies outside the rows. Its first run writes a starter into the file, plain descent, which passes both.

1. **[Momentum](theory/optimiser.md#momentum-adam-and-sign-descent):** keep a velocity in `state`, `v = 0.9 v + g`, and return `w - 0.01 v`.
2. **One learning rate per weight**, as in the denominator of Adam (RMSProp): keep `s = 0.99 s + 0.01 g^2`, coordinate by coordinate, and return `w - 0.01 g / (sqrt(s) + eps)`, with a small `eps` such as 1e-8 so that nothing is divided by zero.

- **Predict:** which of the two will end at the smallest solution? <!-- predict: choice options="both; only momentum; only the one with a learning rate per weight; neither" -->
- **Run:** `python -m dllabs.tools.check_rule my_lab/my_rule.py`, once with each rule.

<!-- block: discuss id=my_rule_why after=runs -->
**Questions:** write momentum's velocity after three steps as a sum of gradients. Why does that keep its steps in the rows? What does dividing coordinate by coordinate do to a combination of the rows? The checker also says where each rule ends from Part 1's large random start: why there, for every rule that passed?

### Extra: Adam, kept in the rows

<!-- block: implement id=adam_rows file=my_lab/my_adam.py -->
Adam adapts its step to the size of the gradients it has seen, and that is what took it out of the rows. In `my_lab/my_adam.py`, write a rule that still adapts its step from the gradients seen so far, but ends at the smallest solution. Start from [Adam](theory/optimiser.md#momentum-adam-and-sign-descent) as the theory note writes it, keep its running average of the gradient, `m`, and change only what `m` is divided by.

- **Run:** `python -m dllabs.tools.check_rule my_lab/my_adam.py`

<!-- block: discuss id=adam_rows_cost after=runs -->
**Question:** what did your rule give up that Adam had? Think of a weight whose gradient is always a hundred times smaller than the others': how fast does it move under Adam, and under your rule?

### Extra: one batch at a time

<!-- block: predict-run -->
Most training does not use every example at every step. [Stochastic gradient descent](theory/optimiser.md#batch-size-and-epochs) (SGD) takes a random mini-batch per step, here 4 of the 20 examples, so each step follows the gradient of only 4 equations, and a different 4 each time.

- **Predict:** where does stochastic descent from zero end? <!-- predict: choice options="at the smallest solution, like descent from zero; at another exact solution; it does not fit exactly" -->
- **Run:** `which_solution --with-sgd`
- **Look at:** the last row of the table, the only new one: the rows above it are your Part 1 run again, unchanged (same seed, same examples, and none of them uses batches). Then the last panel of `weights.png`.

<!-- block: discuss id=sgd_rows after=runs -->
**Question:** each step saw only 4 of the 20 equations. What is each of its steps a combination of? Why does that bring it to the same `w` as full-batch descent from zero?

## Part 2. Learning rate and curvature (15 min)

### One weight

<!-- block: by-hand id=lr_guess fields="learning rate η" -->
In Part 1 the starting point decided which solution you got. Here the other setting you always choose: the learning rate. Lecture 5 notes, §2.2, give its limit: on a quadratic, gradient descent converges only if `η < 2 / λ_max`, where `λ_max` is the largest curvature. This page shows where the 2 comes from, on one weight.

Gradient descent on `f(w) = 25 w^2`, from `w = 1`:

![The parabola 25 w², the start at w = 1 with slope 50, and the bottom at w = 0](theory/figures/optimiser-parabola.svg)

One step moves `w` by `η * 50 w`. Which `η` makes the first step land exactly on the bottom, `w = 0`?

### A larger learning rate

<!-- block: explore widget=step_size_parabola after=lr_guess -->
Now make `η` larger and watch the path. Each step multiplies `w` by the same number, `1 - 50 * η`: between -1 and 1 the path shrinks to 0, beyond -1 it grows. So the limit is `η = 2 / 50`. The 50 is the [curvature](theory/optimiser.md#curvature-hessian-and-sharpness) of the loss, its second derivative; with curvature `c` the limit is `2 / c`, the lecture's `2 / λ_max` for one weight.

*Try η = 0.045.* Every step still goes against the gradient, towards the bottom. Why does the loss grow anyway?

### Two directions

<!-- block: predict-run -->
The valley `f(x, y) = (25 x^2 + y^2) / 2` is steep across (curvature 25) and flat along (curvature 1). Lecture 5 notes, §2.2, work out the same kind of valley (`x^2 + 19.5 y^2`, curvatures 2 and 39): each direction has its own limit `2 / c`, descent diverges if it diverges in either, so the largest curvature sets the limit. Here it is `2 / 25 = 0.08`. The two runs check it, one just under and one just over. Each run draws the path in `paths.png`.

- **Run:** `trajectories --lr 0.076`
- **Run:** `trajectories --lr 0.081`
- **Look at:** which run diverged, then the path of plain descent in `paths.png`: in which direction does it zigzag?

### Step by step

<!-- block: explore widget=valley_paths after=runs -->
The same valley, computed in the page with the same rules as your runs. Press **Play**, then switch between the two learning rates. Watch what each step does to `x` and to `y`.

### A network

<!-- block: predict-run -->
The lecture's limit is for a quadratic, whose curvature is the same everywhere. Does a network meet that assumption? A small network, trained on 500 digits with full-batch gradient descent. With full batches its loss landscape is fixed (the same 500 digits at every step), but the landscape is not equally curved everywhere: the curvature at the current weights changes as the weights move across it. Why: the output of a network is not linear in its weights, so its loss is not a quadratic. Take the smallest network, one input `x` and two weights in a row, output `f(x) = a b x`. The curvature of the loss `(a b x - y)^2` along `a` is `2 b^2 x^2`: it depends on the other weight, `b`. In a network every weight acts through the weights of the other layers, and through the slope of each tanh unit, which depends on its input, so when the weights move the curvature moves too. Part 1's model, `f = A w`, is linear in `w`: its curvature is the same everywhere.

The run measures the [sharpness](theory/optimiser.md#curvature-hessian-and-sharpness), the curvature in the most curved direction, and draws it in `curvature.png` next to the limit `2 / η`.

- **Predict:** with η = 0.5 the limit is 4, and the sharpness starts at about 4.6, above it. Does training diverge, as in the valley? <!-- predict: choice options="it diverges; it trains anyway" -->
- **Run:** `sharpness --lr 0.5`

<!-- block: discuss id=step_size after=runs -->
The sharpness started above `2 / η`, yet training worked: it fell to the limit and stayed there while the loss kept falling. In full-batch gradient descent this is the usual case, called the [edge of stability](theory/optimiser.md#edge-of-stability) (Cohen et al., 2021). With mini-batches the picture changes: module M9.

**Question:** the learning rate sets the speed of training. What else does it set?

### Extra: Adam and the limit

In this part plain descent diverged when `η` was above the [limit](theory/optimiser.md#stability-of-gradient-descent) `2 / c`. The reason is the size of its step. The step of plain descent is `step = η g`, and on a bowl of curvature `c`, at a distance `d` from the bottom, the gradient is `g = c d`. So `step = η c d`: the more curved the bowl, the longer the step, and once `η c > 2` it lands farther from the bottom than it started.

[Adam](theory/optimiser.md#momentum-adam-and-sign-descent), the optimiser of Part 1, does not step by η times g. For each weight it keeps two running averages: `m`, of the gradient, and `v`, of the squared gradient. Its step is η times m̂ divided by √v̂, where the hats correct for both averages starting at zero. Lecture 5 notes, Exercise 4, show that Adam is scale-invariant: multiply all the gradients of one weight by a positive constant and its steps do not change, so they have a size of the order of η whatever the gradient.

<!-- block: explore widget=adam_first_step -->
The figure checks it on Adam's first step for one weight, computed line by line as in `adam` in `src/dllabs/optim/updates.py`, next to the step of plain descent, both with `η = 0.01`. Move the size of the gradient from very small to very large, and watch the last line of the table. Which line makes the size of `g` disappear?

<!-- block: discuss id=adam_first -->
**Question:** plain descent lands farther from the bottom of a bowl of curvature `c` than it started once `η c > 2`, at any distance from the bottom. Adam's first step starts at a distance `d` from the bottom. When does it land farther from the bottom than it started? Does the curvature enter? If not, what decides?

<!-- block: read after=adam_first -->
**Not free of limits for ever.** That was the first step. Later, while the gradients stay small, `v̂` shrinks and the learning rate of each weight, η divided by √v̂, grows. It can grow until it meets a limit of its own: in Part 1's figure on the page *Inside the 100 dimensions*, Adam's training loss falls to about `10^-14` by step 500, then rises again from about step 3,000 and jumps between `10^-6` and `10^-3` until the end. The solution does not move (the jitter is along the rows), but the cause is the one of this part: a step too long for the curvature.

## Part 3. Bigger models (15 min)

### The set-up

<!-- block: predict-run -->
Parts 1 and 2 kept the model fixed. Here its size changes, and with it the number of exact fits. Lecture 6.1, *Over-parametrization often helps* (Lecture 6 notes, §1.6), showed [double descent](theory/optimiser.md#double-descent-and-random-features) on digits: as the model grows, the test error rises to a peak, then falls again. This part checks it on a small problem.

100 training points, each with 20 inputs. Their targets follow a fixed linear rule, `y = x · v` for a vector `v` we drew, plus noise; the test points have no noise. A fixed random layer turns `x` into `F` features, and only the `F` output weights are fitted, directly, with no gradient descent. When many output weights fit exactly, the smallest is taken, as gradient descent from zero would (Part 1). `F` goes from 10 to 3,000.

![The random-features model: input, a fixed random layer, F features, F fitted output weights; 100 training points are 100 equations for the F weights](theory/figures/optimiser-features.svg)

- **Run:** `double_descent`
- **Look at:** `test_error.png`: at how many features is the test error highest, and how does that compare with the number of training points? Compare the test error there with the errors at 60 and at 3,000 features.

### Take the noise away

<!-- block: predict-run -->
At `F = 100` there is exactly one fit, and it has to pass through every training point. The box at the end of Lecture 6 notes, §1.6, blames the peak on the noise: that one fit follows the noise, magnified. What if there is no noise?

**Reason it out**, one step at a time:

<!-- steps -->
1. The features are ReLUs of random projections. Can 100 of them represent the linear rule exactly?
2. If not, the part of the targets they cannot represent is still in the targets, with or without noise.
3. Does the single exact fit at `F = 100` have to follow that part too?

- **Predict:** with `--noise 0`, will the peak at 100 features remain? <!-- predict: choice options="it disappears; a peak remains at 100 features; the peak moves elsewhere" -->
- **Run:** `double_descent --noise 0`

### More training points

<!-- block: predict-run -->
In the figure of the set-up, the peak sits where the number of unknowns, `F`, equals the number of equations. Lecture 6 notes, §1.6, put it at the same place, as many features as training samples, so with 200 training points it should move to 200 features: the run checks that. What the lecture does not say is what happens to the rest of the curve.

**Reason it out**, one step at a time:

<!-- steps -->
1. With 100 points, the error fell from the peak at 100 features to its lowest at 3,000. At 3,000 features, how many times the number of training points is that? And with 200 points?
2. So which of the two fits at 3,000 features is nearer its own peak?
3. More training points usually lower the test error. Here they also move the peak, and the descent after it, towards 3,000 features. At 3,000 features, which of the two effects do you expect to be larger, and why?

- **Predict:** with 200 training points instead of 100, and the usual noise, will the test error at 3,000 features be lower or higher? <!-- predict: choice options="lower with 200 points; about the same; higher with 200 points" -->
- **Run:** `double_descent --n-train 200`
- **Look at:** the row of 200 features, as many as the training points, against its neighbours: is the peak where the lecture puts it? Then the row of 3,000 features, against the same row of your first run.

<!-- block: discuss id=peak after=runs -->
**Explain** the noise-free run: what did the single exact fit follow when the targets had no noise? And why did more training points make the fit with 3,000 features worse?

**Reading, afterwards:** Schaeffer et al. (2023), "Double Descent Demystified" (arXiv 2303.14151), explains this with linear regression only.

### Extra: a penalty

<!-- block: predict-run -->
Ridge regression adds an L2 penalty `λ |w|^2` to the squared error (here λ = 1): it gives up some of the fit in exchange for smaller weights, so it no longer has to pass through every training point.

**Reason it out:** the peak came from the single exact fit at 100 features, forced through the noise. With the penalty, does the fit at 100 features still have to pass through every point?

- **Predict:** what happens to the curve near the peak? <!-- predict: choice options="the peak stays as high; the peak is lower or gone; the peak moves" -->
- **Run:** `double_descent --ridge 1`

## Part 4. Training after the fit (15 min)

### The task

So far, training stopped once the training data was fitted. Here it goes on.

A network learns the sum of two numbers modulo 53, `(a + b) % 53` in Python: the input is two numbers from 0 to 52, the output one of 53 classes. Of the 53 × 53 = 2,809 pairs, a random half are for training and the other half for testing, so a test pair is never seen in training. Each number enters as a row of 64 learned values, its embedding, not as the number itself, so the network is not told that 52 is close to 51 or that it wraps to 0. The network has one hidden layer of 256 units and is trained with AdamW, which also shrinks every weight a little towards zero at each step ([decoupled weight decay](theory/optimiser.md#regularisation-ridge-and-weight-decay), strength 1).

![All 2,809 pairs (a, b), half for training and half for testing, and the network: each number as 64 learned values, 256 hidden units, 53 scores](theory/figures/optimiser-modular.svg)

### Train long after the fit

<!-- block: predict-run -->
Training accuracy reaches 100% within 200 steps; the run goes on to step 5,000 and draws both accuracies in `accuracy.png`. It is the longest run of the lab: start it now and reason while it trains.

**Reason it out**, one step at a time:

<!-- steps -->
1. Training accuracy is 100%: every training pair gets the right class. Is the cross-entropy loss then exactly zero, or can it still fall?
2. Weight decay pulls every weight towards zero at every step. After step 200, do the weights stop changing?
3. In Part 1 many weight vectors fitted the data, and the optimiser decided which one you got. Many networks fit these 1,404 training pairs too. Which kind would weight decay prefer?

- **Predict:** what does the test accuracy do from step 200 to step 5,000? (Chance is 1 in 53, about 2%.) <!-- predict: choice options="stays near chance; rises together with training; rises late, long after training fits; rises then falls" -->
- **Run:** `delayed_generalisation`
- **Look at:** `accuracy.png`, and the step at which test accuracy passed 95%.

### One weight decay per pair

<!-- block: sweep key=generalised_at_step -->
**Class sweep.** The same run with one weight decay per pair (the run before used 1). Keep the default seed.

- **Predict:** with your value of D, at which step will test accuracy pass 95%? Your run with weight decay 1 passed it at the step in its table; a larger D pulls harder towards small weights, a smaller one less. Write 0 for never. <!-- predict: number key=generalised_at_step -->
- **Class sweep:** `delayed_generalisation --weight-decay D`, with D one of 0, 0.1, 0.3, 1, 3 or 10, one value per pair.

<!-- block: discuss id=decides after=runs -->
Test accuracy that rises long after the training set is fitted is called [grokking](theory/optimiser.md#grokking) (Power et al., 2022).

**Question:** what decides whether, and when, the network generalises?

## Part 5. More than one objective (15 min)

### Two bowls

<!-- block: explore widget=weighted_sum -->
A loss is often a sum of several objectives: two tasks, or a fit plus a penalty. The weights of the sum are one more setting that decides which solution you get.

The objectives `f1(x) = x^2` and `f2(x) = (x - 2)^2` pull `x` towards 0 and towards 2. Every `x` from 0 to 2 is [Pareto optimal](theory/optimiser.md#several-objectives-and-the-pareto-front): neither loss can improve without the other getting worse. On the right, each of them is a point `(f1, f2)`. Move the weight: does the minimum of the weighted sum move smoothly, and does every point of the curve get chosen by some weight?

### One shared unit

<!-- block: predict-run -->
A small network learns two unrelated tasks from the same 2,000 points of 10 inputs: `sin(x · a)` and `cos(1.5 x · b)`, with `a` and `b` random. Both go through one narrow shared layer of `width` units, then each task has its own output. The loss is `weight * loss1 + (1 - weight) * loss2`. The run prints the error (MSE) of each task, where always predicting the mean gives about 0.5, and draws both over training in `losses.png`. It also prints the cosine between the two tasks' gradients on the shared weights (-1 means exactly opposed).

**Reason it out**, one step at a time:

<!-- steps -->
1. In the figure of two bowls, equal weights gave a point halfway along the curve, each loss half-good: that is what a weighted sum gives when each loss is a bowl.
2. Here the shared layer has **one** unit: a single number for each input. And the two targets have nothing to do with each other.
3. Can one number serve both tasks halfway?

- **Predict:** with one shared unit and equal weights, will both tasks be learned half-well? <!-- predict: choice options="both half-well; one learned, one ignored; both well; neither" -->
- **Run:** `two_tasks --width 1 --weight 0.5`
- **Look at:** `losses.png`: when did one task stop improving?

### Weight by width

<!-- block: grid id=tradeoff each choices="task 1 only; task 2 only; both; neither" -->
The weight is the one on task 1. For each row, predict which tasks are learned, then run it from its row, with the default seed. In class, share the rows between pairs.

| Run | Your prediction: which tasks are learned? | What happened |
|---|---|---|
| Width 1, weight 0.35 | | |
| Width 1, weight 0.65 | | |
| Width 4, weight 0.35 | | |
| Width 4, weight 0.65 | | |

- **Run:** `two_tasks --width 1 --weight 0.35`
- **Run:** `two_tasks --width 1 --weight 0.65`
- **Run:** `two_tasks --width 4 --weight 0.35`
- **Run:** `two_tasks --width 4 --weight 0.65`

### The units of one loss

<!-- block: predict-run -->
Nothing about the tasks changes, only the units of the second loss: it is multiplied by 100, as if it were measured in centimetres instead of metres.

**Reason it out.** With weights 0.5 and 0.5, the loss is `0.5 * loss1 + 0.5 * 100 * loss2`. Divide it by 50.5: which weights on the original two losses is this?

- **Predict:** with one unit and equal weights, what will the network learn now? <!-- predict: choice options="both half-well; task 1 only; task 2 only; neither" -->
- **Run:** `two_tasks --width 1 --weight 0.5 --scale-task-2 100`

<!-- block: discuss id=objectives_q after=runs -->
**Questions:** is there a smooth trade-off, as in the figure with two bowls? What decides whether the two objectives conflict at all? What is the hidden weight in a sum of losses?

## Part 6. Do small batches generalise better? (15 min)

### The claim

<!-- block: discuss id=audit -->
Until now every step used the whole training set. Here each step uses a mini-batch, and the batch size is the setting under test.

A measured table: a dense digit classifier trained on 2,000 digits with plain stochastic gradient descent for 10 epochs (10 passes over the training data), then tested on 2,000 other digits.

| Learning rate | Batch 16 | Batch 256 |
|---|---|---|
| 0.02 | 89% | 64% |
| 0.1 | 90% | 84% |
| 0.5 | 93% | 90% |

![One pass over the 2,000 training digits, cut into batches of 16 and into batches of 256; each batch is one update](theory/figures/optimiser-batches.svg)

**Audit:** the numbers were measured correctly. Why does the conclusion "small batches generalise better" not follow from them? Count the updates each run made in its 10 epochs.

### A fair comparison

<!-- block: predict-run -->
Design a fair comparison, then run it. The first run reproduces one cell of the table; it also prints the number of updates and the training loss. `--updates N` fixes the number of updates.

- **Run:** `batch_grid --batch-size 16 --lr 0.1`
- **Look at:** the number of updates and the training loss.
- **Predict:** batch 256 at learning rate 0.1, with the same number of updates as batch 16: what test accuracy will it reach? <!-- predict: choice options="about 84%, as in the table; about 90%, like batch 16; clearly above batch 16" -->
- **Run:** `batch_grid --batch-size 256 --lr 0.1 --updates N`, with N the number of updates your design needs.

<!-- block: discuss id=report after=runs -->
**Report:** what remains of the gap? What else differs between your two runs that a fair report must state?

## One derivation: why 2 divided by the curvature, and why the minimum-norm solution?

Work this out on paper, after the lab if you run out of time. Step 1 gives the limit used in Part 2, steps 2 and 3 the solution of Part 1.

<!-- block: derive id=derivation -->
**Stability.** Take `f(w) = (c / 2) w^2`, with curvature `c`. One step of gradient descent with learning rate `η` gives `w' = w - η c w`.

1. Write `w'` as a multiple of `w`. For which `η` does `|w|` shrink?

With many weights, each direction around a minimum has its own curvature, as in Part 2's valley: one step multiplies the part along each direction by its own number, and the sharpest direction sets the limit.

![Level lines of a loss near a minimum, and the loss along its sharpest and flattest directions](theory/figures/optimiser-curvature.svg)

**The solution gradient descent finds.** Take `f(w) = |A w - b|^2 / 2` with fewer equations than unknowns.

2. Compute the gradient. Show that it is always a combination of the rows of `A`.

![The line of all solutions of one equation in two unknowns, circles of equal norm around the origin, and the smallest one that meets the line](theory/figures/optimiser-minimum-norm.svg)

3. Starting from `w = 0`, what can you say about every iterate? Why does that single out the minimum-norm solution? (Any solution can be split into a part that is a combination of the rows of `A` and a part `u` with `A u = 0`.)

## Closing check (10 min)

<!-- block: quiz id=closing -->
1. Gradient descent with a small enough learning rate, started from zero on a linear problem with more unknowns than equations converges to: (a) a random solution; (b) the solution with the most zeros; (c) the solution of smallest norm; (d) it does not converge. [Part 1]
2. Full-batch gradient descent with learning rate 0.5 trains the network of Part 2, whose sharpness (largest Hessian eigenvalue) starts at 4.6, above the limit `2 / 0.5 = 4`. What happens? (a) the sharpness drops to about 4 and training goes on; (b) training diverges, as in the valley; (c) the sharpness stays at 4.6 and the loss stalls; (d) the sharpness falls to zero with the loss. [Part 2]
3. A random-features model is fitted, with the minimum-norm solution, to 100 points whose targets have no noise at all. Its test error against the number of features: (a) falls steadily, since there is no noise to amplify; (b) falls, then rises without end; (c) still has a peak near 100 features; (d) is zero from 100 features on. [Part 3]
4. The network learning addition modulo 53 fits its training pairs by step 200 with weight decay 1. With weight decay 3 instead, its test accuracy passes 95%: (a) later; (b) earlier; (c) never, because it can no longer fit the training pairs; (d) at the same step. [Part 4]
5. On the problem of Part 1, gradient descent from a large random start reaches zero training loss. The solution it ends at: (a) is the minimum-norm solution; (b) keeps for ever the part of the start that the equations cannot see (its component in the null space of `A`); (c) is sparser than the minimum-norm solution; (d) depends only on the learning rate. [Part 1]

## Coding challenge: a direction for two tasks (optional, about 60 min)

### Write PCGrad

<!-- block: implement id=pcgrad file=my_lab/my_combine.py -->
In Part 5 a weighted sum combined the two tasks, and the weight decided which task won. With a shared layer of two units, a fixed weight can leave one task unlearned on some seeds. [PCGrad](theory/optimiser.md#several-objectives-and-the-pareto-front) (Yu et al., 2020) combines the two gradients on the shared weights instead: when their dot product is negative, each is replaced by its projection onto the plane perpendicular to the other, both from the original gradients, and the step follows their average. Write it as `combine(g1, g2)` in `my_lab/my_combine.py`: `g1` and `g2` are the two tasks' gradients on the shared weights, each flattened into one vector, and the function returns the direction for the shared weights.

The checker tries your function on 300 pairs of random vectors (agreeing, opposed, exactly opposite) and checks three things: that the direction never points against either task (a dot product of 0 or more with `g1` and with `g2`), that it lowers both when they agree, and that it equals PCGrad. Its first run writes a starter, the plain average `0.5 (g1 + g2)`.

- **Predict:** which checks will the plain average fail? <!-- predict: choice multi options="never against either task; moves when the tasks agree; the same as PCGrad; none" -->
- **Run:** `python -m dllabs.tools.check_combine my_lab/my_combine.py`, first on the starter, then until your PCGrad passes all three.
- **Run:** `two_tasks --width 2 --combine my_lab/my_combine.py`
- **Run:** `two_tasks --width 2 --surgery`
- **Look at:** the last two runs: the lab's own PCGrad (`--surgery`) against yours, on the same seed.

### A direction of your own

<!-- block: implement id=own_direction file=my_lab/my_direction.py -->
PCGrad is one way of never stepping against either task. Another: among all the combinations `a g1 + (1 - a) g2` with `a` between 0 and 1, take the shortest. This is the multiple-gradient descent algorithm, [MGDA](theory/optimiser.md#several-objectives-and-the-pareto-front) (Désidéri, 2012; Sener and Koltun, 2018). Find `a` on paper first: minimise the squared length over `a`, then clip it to `[0, 1]`. Or try an idea of your own. Write it as `combine(g1, g2)` in `my_lab/my_direction.py`; it must pass the first two checks, and it may differ from PCGrad.

- **Run:** `python -m dllabs.tools.check_combine my_lab/my_direction.py`
- **Run:** `two_tasks --width 2 --combine my_lab/my_direction.py --seed 0`
- **Run:** `two_tasks --width 2 --combine my_lab/my_direction.py --seed 1`
- **Run:** `two_tasks --width 2 --combine my_lab/my_direction.py --seed 2`
- **Look at:** the two losses of every run, against those of PCGrad on the same seeds (`two_tasks --width 2 --surgery --seed S`) and of the weighted sums of module M4.

<!-- block: discuss id=own_direction_report after=runs -->
**Questions:** does your direction always learn both tasks? Is it better than PCGrad on both losses, on one, or on neither? A weighted sum gives up a task on some seeds: what in your direction prevents that? With three seeds, what would you claim, and what would you not?

## Optional modules (about 25 min each)

- **M1. Weight decay is not an L2 penalty.** `weight_decay_vs_l2`. The Supplement to lecture 5, *Regularization and Adam: why L2 and adaptive steps clash, and how AdamW fixes it*, explains why an L2 penalty `(λ / 2) |w|^2` and decoupled weight decay are the same for plain gradient descent and not for Adam. The run checks both on a small regression whose inputs have very different scales, with the same strength λ = 0.1. **Predict:** with Adam, which of the two ends with the larger weights? The Supplement's section *What AdamW actually optimizes* helps.
- **M2. Is Adam sign descent?** `which_solution --with-sign-descent`. [Sign descent](theory/optimiser.md#momentum-adam-and-sign-descent) moves every weight by the same amount against the sign of its gradient (here with a learning rate that shrinks like `1 / sqrt(k)` at step `k`). Compare the last two rows.
- **M3. Seek flat regions.** `flat_minima --radius 0`, `0.05`, `0.2`. Sharpness-aware minimisation (SAM; Foret et al., 2021; not the Segment Anything model of the lecture 7 supplement) computes the gradient at a point a distance ρ (`--radius`) uphill from the current weights and applies it at the current weights. What happens to the sharpness at the end, and to the test accuracy?
- **M4. Surgery on conflicting gradients.** `two_tasks --width 2 --surgery`, with three seeds. PCGrad (projecting conflicting gradients; Yu et al., 2020): when the two tasks' gradients on the shared weights have a negative dot product, each is replaced by its projection onto the plane perpendicular to the other. Compare with plain weighted sums at the same width, `two_tasks --width 2 --weight 0.35`, `0.5` and `0.65`, on the same three seeds. Is PCGrad better than a well-chosen weight? What does it save? (The coding challenge has you write PCGrad yourself.)
- **M5. How much weight decay, on digits?** `weight_decay_digits --weight-decay 0`, `3`, `30`. Compare with the sweep in Part 4. When does a regulariser matter?
- **M6. Generalisation without weight decay.** `delayed_generalisation --weight-decay 0 --remove-weight-direction`. The option removes from each gradient its component along the weights themselves (Prieto et al., 2025). **By hand first:** multiply every logit of a classifier by 2. Which predictions change? What happens to the cross-entropy loss?
- **M7. Keep several solutions.** Part 1 showed that many models fit the same data. `uncertainty` trains an [ensemble](theory/optimiser.md#ensembles) of five networks (the members) from different random initialisations, on data with a gap in the middle and nothing beyond `x = 2`, and uses their disagreement. It then builds intervals meant to contain the truth 90% of the time, with a width chosen on a held-out calibration split ([conformal prediction](theory/optimiser.md#conformal-prediction)). The fraction of intervals that contain the truth is the coverage (the output calls it the hit rate).
  - **Predict:** where will the members disagree most? Will intervals with 90% coverage on held-out data have 90% coverage in the gap, and outside? Run `uncertainty`, look at `predictions.png`, then `uncertainty --members 1` and `uncertainty --members 20`. What exactly does the 90% promise cover?
  - **Predict:** with 50 calibration points, how far from 90% can the coverage of one calibration land? Run `uncertainty --splits 100 --calibration 50` (100 calibrations, each on 50 fresh points), look at `coverage_spread.png`, then repeat with `--calibration 1000`.
  - The last run uses a small digit classifier that ships with the course in `checkpoints/digit_classifier.pt` (two convolutional layers and one linear layer, about 96% right on upright test digits; it has never seen a rotated digit). It outputs prediction sets, the digits it cannot rule out, calibrated on upright digits to contain the true digit 90% of the time. **Predict:** as the digits are rotated, do the 90% sets grow or shrink? Run `conformal_digits` and compare the two kinds of set (naive, and APS, adaptive prediction sets; Romano et al., 2020). Is a smaller set a more certain one?
- **M8. A learning rate below the limit.** `sharpness --lr 0.2 --train-steps 4000`. The same network as in Part 2, with a limit `2 / η = 10` far above the starting sharpness. **Predict:** does the sharpness fall, stay put or rise, and where does it end, compared with the limit?
- **M9. Mini-batches and the edge of stability.** `sharpness --lr 0.5 --batch-size 32`, then `--batch-size 8`. The network and learning rate of Part 2, but each step uses a random mini-batch instead of all 500 digits; the sharpness is still measured on all 500. **Predict:** where does the sharpness settle, compared with the limit `2 / η = 4` that full-batch training sat at, and how does it move as the batch shrinks? Which part of the lab does this connect to (look at M3 and Part 6)?

## Names you will meet (no experiments)

- **Bayesian neural networks** put a probability distribution on every weight and average the predictions over it. The idea is the reference point for uncertainty methods, and exact versions do not scale. In practice people use ensembles (M7; Lakshminarayanan et al., 2017), dropout kept on at test time (Gal and Ghahramani, 2016), or a [Laplace approximation](theory/optimiser.md#laplace-approximation), often on the last layer only (Daxberger et al., 2021). Conformal prediction (M7) gives a guaranteed coverage on average, for data like the calibration data.
