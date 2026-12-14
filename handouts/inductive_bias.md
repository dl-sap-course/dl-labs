# Inductive bias

Every architecture makes assumptions about the data before it sees any: a convolution, for example, assumes that nearby pixels belong together and that the same pattern can appear anywhere in an image. These assumptions are the model's [inductive bias](theory/inductive_bias.md#inductive-bias). In this lab you give the same data to models with different inductive biases and measure what each one needs in order to learn, and what happens when an assumption is false.

![What each part changes and what it asks: Part 1, a wave that 16 units can draw exactly, asks whether training finds the weights; Part 2, dense or convolutional on 100 to 10,000 digits, what an assumption is worth; Part 3, every image's pixels shuffled the same way, what a false one costs; Part 4, test digits moved by up to 8 pixels, which layer sees the move](theory/figures/inductive_bias-map.svg)

Background and the standard names of everything used here are in the [theory note](theory/inductive_bias.md) (the *Theory* button on the page).

Three separate questions run through the lab. Can the model represent the function (approximation)? Can training find it (optimisation)? Will it do well on new data (generalisation)?

All commands start with `python -m dllabs.labs.inductive_bias.`

**If the session is 2 hours:** Warm-up (10 min), Part 1 (20), Part 2 (30), Part 3 (10), Part 4 (30), closing check (10). **Leave for later or for home:** the two more rescues of Part 1, the derivation and the modules. The handout below is longer than one session on purpose.

**If you come to this lab after the session's first lab (about 45 min):** the warm-up; Part 3, four short runs; Part 4 up to the remedies, running `conv` and two of the remedy rows; the question on exact invariance; closing questions 3 and 5. At home: Parts 1 and 2, and the other remedy rows.

## Warm-up, on paper (10 min)

### Count the weights

<!-- block: by-hand id=warmup fields="parameters of the dense layer; parameters of the convolution" -->
A dense layer from a 28 × 28 image to 128 units, and a convolution with sixteen 3 × 3 filters on the same image. How many parameters does each have (weights and biases)? What does the convolution assume that lets it be so small?

![Left, a 28 × 28 image with lines from many pixels to one of 128 units: a dense unit has its own weight for every pixel, and a bias. Right, the same image with a 3 × 3 window at three places and one of 16 filters: one 3 × 3 filter and a bias, used at every position](theory/figures/inductive_bias-warmup-count.svg)

### Slide a filter

![The input 0, 1, 1, 0, 0, 0 and the same input shifted one place to the right, 0, 0, 1, 1, 0, 0, each with the filter 1, -1 under its first two positions](theory/figures/inductive_bias-warmup-slide.svg)

<!-- block: discuss id=warmup_slide -->
Slide the filter `[1, -1]` over `[0, 1, 1, 0, 0, 0]`: at each position, multiply and add, without padding. Then do the same on the input shifted one place to the right.

**Questions:** write both outputs. What happened to the output when the input shifted? Now take the maximum of each output: what happened to that?

## Part 1. It exists, but can you find it? (20 min)

### A wave that 16 units can draw

<!-- block: predict-run -->
A network with one input, one hidden layer of `n` ReLU units and one output draws a curve made of straight pieces: each unit adds one bend, so there are at most `n + 1` pieces. The triangle wave of the figure, 8 teeth on [0, 1], has 16 pieces. The file `src/dllabs/bias/triangle_wave.py` writes down the weights of a 16-unit network that draws it exactly: unit `k` switches on at `k/16` and turns the slope from up to down or back. Lecture 6.1, *Benefits of depth*, built such a sawtooth by hand too.

![Left, the triangle wave between 0 and 1 with its 16 straight pieces and its average, 0.5. Right, the first four units of the hand-written network, each a straight line that bends at k/16, and their sum, the first two teeth](theory/figures/inductive_bias-triangle.svg)

The run trains a network of the same shape, 16 units from a random start, by gradient descent (Adam, learning rate 0.003, 6,000 steps) to fit the wave at 801 points. It prints the error, the [mean squared error (MSE)](theory/inductive_bias.md#mean-squared-error) over those points, of the hand-written network, of always predicting the average value of the wave (its MSE is the wave's variance), and of the trained network before and after training.

**Reason it out**, one step at a time:

<!-- steps -->
1. The [universal approximation theorem](theory/inductive_bias.md#universal-approximation) says that a network with one hidden layer and enough units can approximate any continuous function on a bounded interval as closely as you like. Here you need no theorem: what do you already know about 16 units and this wave?
2. Lecture 3.4, *Multi-Layer Perceptrons* (its part 2, *Universal approximation*), lists what the theorem does not say: how many units, and anything about the test error. The lecture 6 notes (§1.5, *Shallow networks cannot follow the sawtooth*) add a third, said of a deep network: nor that gradient descent finds its weights. Where does gradient descent start here, and where would it have to arrive?
3. The loss of a network is not convex in its weights ([the theory note](theory/inductive_bias.md#approximation-optimisation-and-generalisation)). Must descent then end at the best weights there are?

- **Predict:** trained from a random start, does the 16-unit network find the hand-written weights, or others as good? <!-- predict: choice key=error_after options="finds the hand-written weights; finds others as good; ends far worse" -->
- **Run:** `represent_vs_learn`
- **Look at:** `fit.png`, and the error after training next to the error of always predicting the average.

### Try to rescue it

<!-- block: grid id=rescue each key=error_after choices="stays near the constant (0.045 or more); part of the way (0.001 to 0.045); near zero (below 0.001)" -->
Two runs give the network more units than the 16 it needs. One starts it from the hand-written weights with 1% noise added to each weight; that run uses a learning rate of 0.001 instead of 0.003 (a random start ends no better at 0.001 than at 0.003, so the learning rate is not what differs). The constant, always predicting the average, scores about 0.084. For each row, predict the error after training, then run it from its row.

| Run | Your prediction: error after training | What happened |
|---|---|---|
| More units: `--units 64` | | |
| Many more units: `--units 512` | | |
| Start near the answer, 1% noise: `--start-near 0.01` | | |

- **Run:** `represent_vs_learn --units 64`
- **Run:** `represent_vs_learn --units 512`
- **Run:** `represent_vs_learn --start-near 0.01`
- **Look at:** the error before training of the start near the answer: is it already close to zero, or as large as always predicting the average? Does training return to the hand-written solution?

<!-- block: discuss id=theorem after=runs -->
**Reason it out**, one step at a time:

<!-- steps -->
1. Started from the hand-written weights with 1% noise, did training go back to them? Is the hand-written solution a point that training can stay at and return to?
2. So is the difficulty in the solution itself, or in reaching it from a random start?
3. Which rescue from a random start helped, and how far did it get compared with the constant and with the hand-written network?

**Question:** where does the difficulty lie, and what do the rescues add to the lectures' "nor that gradient descent finds its weights"?

## Part 2. The same data, two models (30 min)

### Two models, few images

<!-- block: sweep -->
Two digit classifiers are trained on the same training images and tested on the same 2,000 test images. `dense` has one hidden layer of 128 units, a weight for every pixel and unit. `conv` has two convolutions of 3 × 3 filters, each followed by a 2 × 2 max pooling, then a linear layer from its 32 maps of 7 × 7 to the ten classes (`src/dllabs/models/classifiers.py`). Both are trained with Adam for 300 steps, each step a batch of 64 training images. Each run prints the test accuracy; the runs together draw the [learning curve](theory/inductive_bias.md#learning-curves-and-sample-efficiency) of each model, its test accuracy against the number of training images.

![The two classifiers layer by layer. dense: a 28 × 28 image, 784 numbers in a row, 128 units with a weight per pixel, a linear layer to 10 outputs. conv: the image, 16 filters of 3 × 3, a 2 × 2 max pooling, 32 filters of 3 × 3, a 2 × 2 max pooling, 32 maps of 7 × 7, a linear layer from 1,568 numbers to 10, with a weight for every class, map and cell](theory/figures/inductive_bias-models.svg)

**Reason it out**, one step at a time:

<!-- steps -->
1. Each first-layer weight of `dense` belongs to one pixel. If no training image of a 7 had ink at some pixel, what has `dense` learned about a stroke there?
2. Each filter of `conv` is used at every position. A stroke it has seen at one place in one image: where else can it recognise it?
3. With only 100 training images, which model gets more out of each image?

In class the runs are shared out, one number of images per pair. Alone, run 100 and 1,000 for each model, and 300 if you like (a convolutional run takes about 10 seconds); for the seed `S`, take 0.

- **Predict:** with 100 training images, which model is ahead on the test images? <!-- predict: choice options="dense, by more than 2 points; within 2 points of each other; conv, by more than 2 points" -->
- **Class sweep:** `learning_curve --model dense --n-train N --seed S`, with N one of 100, 300 or 1000 images.
- **Class sweep:** `learning_curve --model conv --n-train N --seed S`, with N one of 100, 300 or 1000 images.
- **Look at:** the two models at the same number of images, and `examples.png`: eight test digits, each with the class the model gave it.

### More images, longer training

<!-- block: sweep -->
At 3,000 and 10,000 images the runs take 3,000 steps instead of 300 (`--train-steps 3000`). With 300 steps of 64 images the model would see each of 10,000 images less than twice, and the curve would show how long the model was trained rather than how much data it had. Up to 1,000 images, 300 steps are enough: 3,000 steps move the result at 1,000 images by less than a point. A convolutional run of 3,000 steps takes about two minutes; a dense one, about 15 seconds.

**Reason it out**, one step at a time:

<!-- steps -->
1. On the previous page, how many points apart were the two models at 100 images, and at 1,000?
2. With 10,000 training images, strokes appear at almost every position in some image. What does `dense` then still lack that `conv` has built in?

- **Predict:** at 10,000 images, will the gap between the two models be wider than at 1,000, about the same, or narrower? <!-- predict: choice options="wider; about the same; narrower" -->
- **Class sweep:** `learning_curve --model dense --n-train N --seed S --train-steps 3000`, with N one of 3000 or 10000 images.
- **Class sweep:** `learning_curve --model conv --n-train N --seed S --train-steps 3000`, with N one of 3000 or 10000 images.
- **Look at:** the chart under the cards. It draws one line per setting, named by the options that differ from the defaults: "defaults" is `dense` with 300 steps, "model conv" is `conv` with 300 steps, and the two lines with "train-steps 3000" are the runs of this page.

<!-- block: discuss id=gap after=runs -->
**Read the curve:** how many images does the dense network need to match the accuracy of the convolutional one at 1,000? What does the ratio of the two numbers of images measure?

## Part 3. Break the assumption (10 min)

### Shuffle the pixels

<!-- block: predict-run -->
Shuffle the pixels of every image with the same fixed permutation, in training and in test. Then train both models of [Part 2](#part-2) on 1,000 images, with and without the shuffle, with the same seed, so that any difference comes from the shuffle.

![A digit, and its pixels shuffled with one fixed order, the same for every image; nine neighbouring pixels of the digit are marked, and where the shuffle puts them, scattered over the image](theory/figures/inductive_bias-shuffle.svg)

**Reason it out**, one step at a time:

<!-- steps -->
1. `dense` has one weight for every pixel. If every image's pixels are moved in the same way, can its weights be moved in the same way? Would it then compute the same thing?
2. A 3 × 3 filter of `conv` looks at nine neighbouring pixels. After the shuffle, what is in the nine pixels it looks at?

- **Predict:** with the pixels shuffled, which model's test accuracy falls by more than a point? <!-- predict: choice options="dense; conv; both; neither" -->
- **Run:** `learning_curve --model dense --n-train 1000 --shuffle-pixels`
- **Run:** `learning_curve --model conv --n-train 1000 --shuffle-pixels`
- **Run:** `learning_curve --model dense --n-train 1000`
- **Run:** `learning_curve --model conv --n-train 1000`
- **Look at:** `examples.png` of a shuffled run: these are the images the model learned from.

<!-- block: discuss id=shuffle after=runs -->
**Question:** explain both results from what each model assumes.

## Part 4. Equivariant or invariant? (30 min)

### Move the digits

<!-- block: predict-run -->
A layer is [equivariant](theory/inductive_bias.md#equivariance-and-invariance) to shifts if shifting its input shifts its output by the same amount, and invariant to shifts if shifting its input leaves its output unchanged. A digit classifier should be invariant to shifts: a moved digit is the same digit. It should not be invariant to every transformation: turned half a turn, a 6 is a 9.

`conv` of [Part 2](#part-2) is trained on 5,000 centred digits for 600 steps, then tested on the 2,000 test digits, each moved by a random number of pixels in each direction, up to 2, 5 or 8. The pixels the move uncovers are black (first row of the figure).

![A digit drawn on 28 × 28 pixels, centred and moved by (2, -1), (-4, 5) and (7, 6) pixels; in the first row the uncovered pixels are black, in the second the digit wraps around, what leaves one side coming back at the other](theory/figures/inductive_bias-shifts.svg)

**Reason it out**, one step at a time:

<!-- steps -->
1. In the warm-up, the filter's output moved with its input, and its maximum did not change. Which of the two would give a classifier the same answer after a shift?
2. In the figure of `conv` (first page of [Part 2](#part-2)), what reads its last 32 maps of 7 × 7: a maximum over all positions, or a layer with a weight for every cell?
3. So does the warm-up's argument promise anything about `conv`'s answer for a moved digit?

- **Predict:** what accuracy will `conv` keep on test digits moved by up to 5 pixels? <!-- predict: number key="shifted by up to 5" scale=100 unit=% -->
- **Run:** `shifted_test --model conv`
- **Look at:** `shifted.png`: the accuracy on centred digits, then at shifts of up to 2, 5 and 8 pixels, and two test digits at each shift.

### Which layer?

![The two classifiers of Part 2 layer by layer; in conv, the last layer is linear, from 32 maps of 7 × 7 to 10 classes, with a weight for every class, map and cell](theory/figures/inductive_bias-models.svg)

<!-- block: discuss id=which_layer after=runs -->

Lecture 8.3, *Absolute location*, says that YOLO, whose output comes from fully connected layers, can use where an object is in the image, while a convolutional detector is translation-equivariant by construction (Lecture 8 notes, §3.3). `conv` ends in the same way: find that layer in the figure, and in `conv` in `src/dllabs/models/classifiers.py`. The slide stops there, but `conv` also has two max poolings.

**Reason it out**, one step at a time:

<!-- steps -->
1. Each `MaxPool2d(2)` moves its output with its input only for shifts by a multiple of 2 (Exercise 8 (b) of the lecture 4 notes). By how many pixels must a digit move for the maps that reach the last layer to move by exactly one cell?
2. For a digit moved by exactly that much, does the last layer give the same answer?
3. Would removing the two poolings alone make `conv` invariant? Would replacing only the last layer by a maximum over all positions?

**Question:** which layer of `conv` turns a moved map into a different answer, and what would each change of step 3 buy?

### Four remedies

![Four architectures layer by layer. conv: conv 16, pool, conv 32, pool, linear from 1,568 to 10. conv-global-pool: conv 16, pool, conv 32, pool, conv 64, max over all positions, linear 64 to 10. conv-no-downsampling: conv 16, conv 32, conv 64, max over all positions, linear 64 to 10, with zero padding. conv-no-downsampling-wrap: the same with circular padding. Below, one row of a map padded with a zero at each end, or with the value from the other end](theory/figures/inductive_bias-remedies.svg)

<!-- block: grid id=remedies each key="shifted by up to 5" after=which_layer choices="keeps most (above 85%); loses some (50 to 85%); collapses (below 50%)" -->

The dense network of Part 2 makes the first row. Then four remedies for `conv`. One teaches the invariance with data: `conv` trained on digits shifted by up to 5 pixels ([data augmentation](theory/inductive_bias.md#data-augmentation); AlexNet's random crops in Lecture 8.2, *Data augmentation in AlexNet*, are shifts of the same kind). Three build it into the architecture, each a change of `conv` (figure; all in `src/dllabs/models/classifiers.py`):

- `conv-global-pool` replaces the layer that reads every position by [global max pooling](theory/inductive_bias.md#pooling-and-global-pooling), the maximum of each feature map over all positions, followed by a small layer from these maxima to the ten classes. It also has a third convolution, so that each maximum looks at a larger patch.
- `conv-no-downsampling` has three convolutions with no pooling between them, so the feature maps stay 28 × 28, then the same global maximum. Its convolutions use zero [padding](theory/inductive_bias.md#padding): the border of each map is filled with zeros.
- `conv-no-downsampling-wrap` is the same model with circular padding: the border is filled with the pixels of the opposite side, as if the image were wrapped around. It is the network of Exercise 8 (c) in the lecture 4 notes (convolutions, ReLUs, a final global maximum, circular boundaries); the row before it removes one of the exercise's conditions.

The last two rows take two to four minutes each. They are tested with circular shifts (second row of the figure on the page *Move the digits*), the rows above with shifts that fill with black: compare the last two rows with each other only. For each row, predict the accuracy at shifts of up to 5, then run it from its row.

| Model, tested at shifts of up to 5 | Your prediction: accuracy | What happened |
|---|---|---|
| `dense` | | |
| `conv`, trained on shifts of up to 5 | | |
| `conv-global-pool` | | |
| `conv-no-downsampling`, circular shifts | | |
| `conv-no-downsampling-wrap`, circular shifts | | |

- **Run:** `shifted_test --model dense`
- **Run:** `shifted_test --model conv --augment-shift 5`
- **Run:** `shifted_test --model conv-global-pool`
- **Run:** `shifted_test --model conv-no-downsampling --wrap`
- **Run:** `shifted_test --model conv-no-downsampling-wrap --wrap`

### Exactly the same at every shift

![A signal and its shifted copy; below them the output of an equivariant function, which moves by the same shift, and the output of an invariant function, one number that stays the same](theory/figures/inductive_bias-equivariance.svg)

<!-- block: discuss id=exact after=runs -->

**Question:** Exercise 8 (c) of the lecture 4 notes gives conditions under which the answer is **exactly** the same at every shift, and its solution in the notes proves it; the last row of the remedies is that network. Which of the conditions does each of the other rows break, and what did breaking it cost? Do real photographs shift like this?

<!-- block: discuss id=remedies_data after=runs -->
**Discuss:** every remedy here was trained on the same 5,000 images. Which would need more data to cover larger shifts, and why? Which still works for a shift it has never seen?

## Extra: two more rescues

<!-- block: grid id=rescue_more each key=error_after choices="stays near the constant (0.045 or more); part of the way (0.001 to 0.045); near zero (below 0.001)" -->
The same question as Part 1 for two more runs: a deeper network (four hidden layers of 32 units, from a random start), and a start near the answer with ten times more noise.

| Run | Your prediction: error after training | What happened |
|---|---|---|
| Deeper: `--deep` | | |
| Start near the answer, 10% noise: `--start-near 0.1` | | |

- **Run:** `represent_vs_learn --deep`
- **Run:** `represent_vs_learn --start-near 0.1`

## One derivation: why does a convolution shift its output when the input shifts, and why is a maximum unchanged?

Work this out on paper, after the lab if you run out of time. The derivation explains the warm-up and the first two rows of Part 4. Steps 1 and 2 are Exercise 8 (a) and (c) of the lecture 4 notes, *Equivariance and invariance*: if you did it, check your answer against it and go to step 3, which the exercise does not ask.

![A filter of three weights applied at two positions of an eight-number input, each output being the weighted sum of the three inputs under the window](theory/figures/inductive_bias-convolution.svg)

<!-- block: derive id=derivation -->
A filter `w` of width `K` slides over a signal `x`: `out_i = w_0 x_i + w_1 x_(i+1) + ... + w_(K-1) x_(i+K-1)`, or `out_i = Σ_k w_k x_(i+k)`.

1. Let `x'` be `x` shifted one place to the right: `x'_i = x_(i-1)`. Write `out'_i`, the output for the shifted signal, and express it with the outputs of the original signal.
2. What does that say about the list of values `out'_i`, compared with the outputs of the original signal? What about their maximum?
3. The classifier of Part 4 puts a layer after the feature maps that has one weight per position. Why does that undo the property you just showed?

## Closing check (10 min)

<!-- block: quiz id=closing -->
1. The universal approximation theorem says that a large enough network: (a) can represent the function; (b) will learn it by gradient descent; (c) will generalise from few examples; (d) all three. [Part 1]
2. The convolutional network reaches 93% with 1,000 images; the dense network reaches it somewhere between 3,000 and 10,000. The best reading is: (a) the convolutional network has more parameters; (b) the dense network is broken; (c) with enough data the dense network will always overtake it; (d) its assumption is worth three to ten times the data. [Part 2]
3. A convolutional network trained on centred digits fails on shifted digits because: (a) convolution is not shift-equivariant; (b) the layer after the feature maps reads fixed positions; (c) it has too few parameters; (d) the digits are too small. [Part 4]
4. Two learning curves: model A is ahead at 200 examples, model B at 200,000. What is the best reading? (a) A is the better model at every size; (b) B is the better model at every size; (c) A's assumptions fit the data and matter less as data grows; (d) the experiment is flawed. [Part 2]
5. A classifier trained on digits shifted by up to 5 pixels is tested on shifts of up to 8. Compared with shifts of up to 5, its accuracy will most likely be: (a) clearly lower, since it only learned the shifts it saw; (b) the same, since it learned to ignore shifts; (c) higher; (d) at chance. [Part 4]

## Optional modules (about 25 min each)

- **M1. Outside the data.** A network is fitted to `sin(3x)` for `x` between -3 and 3 and then evaluated between 3 and 9 (extrapolation). `extrapolate --activation relu`, then `tanh`, `sine`, `snake`, `fan`. Draw what each will do to the right of the training interval before you run it. Do the [snake activation](theory/inductive_bias.md#activations-with-periodic-structure) `x + sin(x)^2` (Ziyin et al., 2020), designed for periodic functions, and the Fourier analysis network, FAN (Dong et al., 2024), whose layers have sines and cosines of learned frequencies built in, solve the problem?
- **M2. Order does not matter.** The input is a set of ten numbers and the target is the sum of their squares. `sets --model dense --n-train 30` and `sets --model sum --n-train 30`. The second is a Deep Sets model (Zaheer et al., 2017): one small network is applied to each number, the results are added, and a last layer reads the sum. Which assumption does it build in? What can it do that the first cannot even attempt?
- **M3. Equal parameter counts (5 min).** `learning_curve --model dense --hidden 26` has about as many parameters as the convolutional model (20,680 against 20,490). Does the ranking of Part 2 survive?
- **M4. Bias against scale.** No code. Lecture 13.3, slides *Better than ResNets, with large pre-training* and *Accuracy as a function of compute* (Lecture 13 notes, §9), give the reading of the first paper, "An Image is Worth 16x16 Words" (2020, arXiv 2010.11929): the Vision Transformer beats residual networks only after pre-training on 300 million images, and then for 2 to 4 times less compute. Read the abstracts of three later papers: "ConViT" (2021, arXiv 2103.10697), "ConvNets Match Vision Transformers at Scale" (2023, arXiv 2310.16764) and "Scaling MLPs: A Tale of Inductive Bias" (2023, arXiv 2306.13575), which is the comparison of Part 2 at scale. Does the lecture's "for less compute" survive the second? What does the first do for small data sets, and where does the third leave the MLP? Write three sentences on what "the better architecture" means.
- **M5. Audit a headline: "this new network beats the MLP".** [Kolmogorov-Arnold networks](theory/inductive_bias.md#kolmogorov-arnold-networks) (KAN; Liu et al., 2024) put a learned curve on every connection in place of a single weight (read `KANLayer` in `src/dllabs/models/kan.py`). The task `formula` is to fit `exp(sin(pi x1) + x2^2)` from 1,000 points; `--match width` gives both networks the same number of hidden units, `--match parameters` widens the MLP until it has as many parameters as the KAN.
  - `kan_audit --task formula --match width` reproduces the kind of comparison that made the headlines. **Before running anything else**, list what could make this comparison unfair.
  - Then test your list, adding one change at a time: `kan_audit --task formula --match parameters`, then `kan_audit --task formula --match parameters --mlp-layers 2`, then `kan_audit --task formula --match parameters --mlp-layers 2 --train-steps 10000`.
  - Then another task: `kan_audit --task digits --match width` and `kan_audit --task digits --match parameters`. Write the claim you would be willing to sign.
- **M6. A dial for the assumption.** Part 2 measured what a good assumption is worth, and Part 3 what a false one costs. Here the data get a dial. MNIST-1D (Greydanus and Kobak, 2020) has ten classes of signals, 40 numbers each, drawn from ten hand-made shapes; before it is sampled, each shape is circularly shifted by a random number of positions (what leaves one end comes back at the other). `--shift` sets the largest shift: 48 is the original data set, 0 leaves every shape where it was drawn. The shapes are drawn on 72 positions, shifted, then sampled down to the 40 numbers you see, so the dial's shifts are counted in positions out of 72.
  - **By hand first:** count the parameters of the two models in `signal_dense` and `signal_conv` (`dllabs/models/classifiers.py`).
  - **Predict:** which model wins at shift 48, and by how much? And at shift 0? Run `mnist1d` and `mnist1d --shift 0` (about 15 seconds each), and look at `signals.png` of both.
  - Then trace the dial: `mnist1d --shift 0 6 12 24 48` (about a minute and a half), and look at `dial.png`. Compare the accuracies on training and on test signals: which of the three questions of this lab (can it represent, can training find it, will it generalise) does the dense network fail at shift 48? Finish the sentence: "the convolutional network is better on MNIST-1D because ...".
