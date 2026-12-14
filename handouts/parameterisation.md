# Inductive bias with a single example

With a large data set, what a network learns is shaped mostly by the data. In this lab there is a single example: one signal, one picture or one shape, and the network is fitted to it alone. What the network then returns depends mostly on how its output is computed from its parameters: the architecture and the encoding of the input. The assumptions built into that choice are its [inductive bias](theory/parameterisation.md#inductive-bias-and-priors), met in the lab "Inductive bias"; when a network is fitted to a single example, the same assumptions are often called a prior.

![The single example of each part: a signal of three sine waves (Part 1), a picture with half its pixels held out (Part 2), the picture asked between its pixels and outside its square (Part 3), one noisy picture (Part 4), and a keyhole shape stored as its signed distance (Part 5)](theory/figures/parameterisation-map.svg)

Background and the standard names of everything used here are in the [theory note](theory/parameterisation.md) (the *Theory* button on the page).

Commands start with `python -m dllabs.labs.parameterisation.` unless another package is named.


**If the session is 2 hours:** Warm-up (8 min), Part 1 (15), Part 2 (25), Part 3 (12), Part 4 (25), closing check (10). Cards marked **Extra** are skipped first. **Leave for later or for home:** Part 5 (a shape and its gradient). The handout below is longer than one session on purpose.

**If you come to this lab after the session's first lab (about 40 min):** Part 1 without its Extra card; Part 4 with two of its four rows; closing questions 1, 3 and 4. At home: Parts 2, 3 and 5, Part 1's Extra card, and the other two rows of Part 4.

## Warm-up (8 min)

### Two waves in one signal

<!-- block: by-hand id=warmup -->
A network is given a coordinate `x` and must output a value. The figure shows the signal `sin(2πx) + sin(32πx)` for `x` between 0 and 1: a slow wave with 1 period and a fast one with 16, and the same signal stored as 64 samples.

![The signal sin(2πx) + sin(32πx) between 0 and 1, a slow wave with a fast ripple on it, with 64 samples drawn as dots](theory/figures/parameterisation-two-sines.svg)

1. If you had to draw it in two passes, coarse first and fine second, what would the first pass look like?
2. The 64 samples are 64 numbers. Why would anyone store the signal as the weights of a network instead? Give one thing the network can do that the list cannot.

## Part 1. Which part first? (15 min)

### The target and the measure

<!-- block: grid id=waves shared choices="mostly drawn by step 300; mostly drawn by step 3,000; not drawn within 3,000 steps" -->
The warm-up asked how you would draw a signal; here a network draws one. The target is the average of three sine waves with 1, 4 and 16 periods on `[0, 1]`, given at 512 points.

![The three sine waves with 1, 4 and 16 periods, each of amplitude 1/3, and their sum, the target; on the 16-period wave two points 1/32 apart, one at the top and one at the bottom](theory/figures/parameterisation-three-sines.svg)

The plain network is a multilayer perceptron with three hidden layers of 128 units and SiLU activations. It is fed the raw coordinate `x` and trained for 3,000 steps with Adam on the mean squared error (MSE) over the 512 points.

At steps 10, 30, 100, 300, 1,000 and 3,000 the run measures how much of each wave the network has drawn. It fits the network's output, by least squares, with a constant, a straight line, and the sine and cosine of each of the three waves; a wave's amplitude in that fit, divided by its amplitude in the target (1/3), is the number the run reports. So 1 means all of the wave, 0 none of it, and an output that is still a straight line scores 0 on every wave. Call a wave *mostly drawn* from 0.8 on. The run shows these numbers as *Recovered by step*: at each step, three numbers, for the 1-, 4- and 16-period waves in that order.

**Reason it out**, one step at a time:

<!-- steps -->
1. In the figure, two points 1/32 apart go from the top of the 16-period wave to its bottom. How much does the 1-period wave change over the same distance?
2. The plain network receives `x` itself, so the inputs of those two points differ by only 0.03. At the start of training the network's output changes smoothly with its input. Which wave asks the output to change most between nearby inputs?
3. Gradient descent changes the output a little at each step. Which wave would you expect it to reach last, and could anything simpler than the slowest wave come even before it?

For each wave: predict when the plain network will have mostly drawn it, then run once: the run answers every row.

| Wave | Your prediction | What happened |
|---|---|---|
| 1 period | | |
| 4 periods | | |
| 16 periods | | |

- **Run:** `fit_signal_1d --features none`
- **Look at:** *Recovered by step*, wave by wave, then `fit.png`: the network's output after 100, 1,000 and 3,000 steps, over the target in grey. What did the network draw first?

### Fourier features

<!-- block: read -->
Now the coordinate is first mapped to the sines and cosines of 64 frequencies, `sin(b x)` and `cos(b x)`, and the same network is applied to these 128 numbers. These are [random Fourier features](theory/parameterisation.md#fourier-features) (Tancik et al., 2020). The frequencies `b` are drawn once from a normal distribution with mean 0 and standard deviation `--scale`, and they are not those of the three waves: the network still has to build each wave from them.

![Three random Fourier features sin(b p) of a coordinate p between 0 and 1, for standard deviations s = 3, 15 and 60: the larger s, the faster they vary](theory/figures/parameterisation-fourier-features.svg)

The Segment Anything supplement to Lecture 7, §2.3 *Prompt encoder*, uses the same encoding for the position of a click and says why: fed the raw coordinates, a network finds it hard to produce outputs that change quickly with position, because nearby points get nearly identical inputs. It does not say how much sooner the fast wave would come.

<!-- block: explore widget=fourier_phase -->
**One feature at a time.** Move `b` and watch the two points, the top and the bottom of the 16-period wave, 1/32 apart. For which `b` does the feature itself go from near its top to near its bottom between them?

<!-- block: predict-run -->
**Reason it out**, one step at a time:

<!-- steps -->
1. With `--scale 30`, many features have `|b|` between 15 and 60. Over a distance of 1/32, by how much does the phase `b * x` of such a feature turn? Check two values of `b` on the figure above.
2. Two points half a period of the 16-period wave apart: do their 128 inputs still look nearly identical to the network?
3. Built from these inputs, is the 16-period wave still much harder for the network than the 1-period wave?

- **Predict:** with this encoding, how much of the 16-period wave will be drawn at step 100, from 0 to 1? Compare with your plain network's row at step 100. <!-- predict: number key=recovered_by_step.100.2 -->
- **Run:** `fit_signal_1d --features fourier --scale 30`
- **Look at:** the row at step 100, and `fit.png` against the one of the plain run.

<!-- block: discuss id=encoding after=runs -->
**Question:** the network is the same. The supplement says why fast detail is hard for a plain network, not whether it comes late or never. In your plain run, did the 4-period wave come late or never? So what did the encoding change: what the network can represent, or how soon it learns it? (The order in which the plain network drew the waves has a name: [spectral bias](theory/parameterisation.md#spectral-bias), Rahaman et al., 2019.)

### Extra: can represent, cannot learn

<!-- block: predict-run -->
The target is now a triangle wave with 8 teeth, 16 straight pieces. A network with one hidden layer of 16 ReLU units can draw it exactly, since each unit adds one bend, and hand-written weights that do so exist. Yet that network trained from a random initialisation ends with an MSE of about 0.08, no better than predicting the mean (0.084). The plain network of this lab, with three hidden layers of 128 units, is far larger. Each run prints the MSE at the same steps as before (*Error by step*), the MSE at the end (*Error*) and the MSE of predicting the mean (*Constant error*).

![A triangle wave between 0 and 1 with 8 teeth, a bend every 1/16, and its mean 0.5](theory/figures/parameterisation-triangle.svg)

- **Predict:** which of the two runs will learn the wave? <!-- predict: choice options="the plain network; the one with Fourier features; both; neither" -->
- **Run:** `fit_signal_1d --target triangle --features none`
- **Run:** `fit_signal_1d --target triangle --features fourier`
- **Look at:** *Error* against *Constant error* in each run, and `fit.png`: which output follows the teeth?

<!-- block: discuss id=triangle after=runs -->
**Question:** the large plain network fails too, and the same network with Fourier features succeeds. What does that say about this lab's network?

## Part 2. Fit a picture (25 min)

### Half the pixels

<!-- block: predict-run -->
Part 1 fitted a line of 512 values; now a picture. A network that takes the coordinates of a pixel and outputs its brightness is a [coordinate network](theory/parameterisation.md#coordinate-networks), also called an implicit neural representation (INR): the picture is stored in its weights. Here it is trained for 800 steps on a random half of the pixels of a 128 x 128 picture of the square `[-1, 1]^2`, and scored on the other half, which it never sees.

![The 128 x 128 picture, a disc with a sharp edge over a smooth wavy pattern, and a 12 x 12 crop at the disc's edge split into training pixels and held-out pixels](theory/figures/parameterisation-held-out.svg)

Quality is the [PSNR](theory/parameterisation.md#psnr) (peak signal-to-noise ratio), `10 log10(1 / MSE)` in decibels (dB): higher is better, and every 6 dB more halves the typical error of a pixel. The usual convention is brightness in `[0, 1]`; this picture takes values between -1 and 1, so compare its PSNR only with other runs on the same picture.

- **Predict:** what does a plain network produce for a picture with a sharp edge? <!-- predict: choice options="a sharp edge; a blurred edge; noise around the edge" -->
- **Run:** `fit_image --features none`
- **Look at:** `picture.png`: the picture and the network's version of it, side by side; and the quality on training and held-out pixels.

### How fast the features vary

<!-- block: sweep key="psnr.held-out pixels" -->
With Fourier features, `--scale` (the bandwidth: the standard deviation of the random frequencies `b`) sets how fast the sines and cosines of the coordinate vary. Neighbouring pixels are 2/127 ≈ 0.016 apart, and a held-out pixel nearly always has a training pixel next to it.

![Three random Fourier features for s = 3, 15 and 60: the larger s, the faster they vary](theory/figures/parameterisation-fourier-features.svg)

**Reason it out**, one step at a time:

<!-- steps -->
1. At scale 80, many features have `|b|` between 40 and 160. By how much does their phase turn from one pixel to the next?
2. The loss is computed on training pixels only. Does anything in it say what the output should be at a held-out pixel?
3. At the smallest scale, can the features change fast enough to draw the disc's sharp edge?

- **Predict:** at the largest scale, 80, what will the held-out pixels look like? <!-- predict: choice options="blurred, as at the smallest scale; close to the picture, as on the training pixels; speckled noise" -->
- **Class sweep:** `fit_image --features fourier --scale S`, with S = 1, 2, 5, 10, 30 and 80. Run at least three of them: one low, one in the middle, one high.
- **Look at:** your runs side by side: quality on held-out pixels against the scale; then, on the cards of your smallest and largest scale, the quality on training pixels beside it, and `picture.png`.

<!-- block: discuss id=scale after=runs -->
**Questions:** what did you see at the smallest scale you ran, and at the largest? Which of the two numbers shows the difference? Is there a single best scale?

## Part 3. Ask where it was never trained (12 min)

### Between the pixels and outside

<!-- block: predict-run -->
Part 2 scored the network on pixels of the same grid. Now the network is trained for 1,500 steps on every pixel of a coarser grid, 64 x 64 over the square `[-1, 1]^2`, so its training pixels are 2/63 ≈ 0.032 apart: twice as far apart as in Part 2. It is then asked for the picture on a grid four times finer (256 x 256), and outside the square it was trained on, up to `[-1.5, 1.5]^2`. The picture is a formula, so the truth is known everywhere. The run prints the quality on the training grid, between the pixels, and outside the square.

![Left: the training square from -1 to 1 with the picture, inside a larger square up to 1.5 where the network is asked but never trained. Right: a corner enlarged, with the 64 x 64 training points and the 256 x 256 points asked between them](theory/figures/parameterisation-grids.svg)

**Reason it out**, one step at a time:

<!-- steps -->
1. Does the loss say anything about the output outside the square?
2. Each feature `sin(b · p)` repeats along its own direction, with its own period. The `b` are random: do the 64 features repeat together, with one common period?
3. For the network to continue the picture, it would have to know the formula that made it. Was it shown anything outside the square?

- **Predict:** outside the square, will the picture continue, repeat, or show nothing meaningful? <!-- predict: choice options="the picture continues; a copy of the picture; nothing meaningful" -->
- **Run:** `fit_image --features fourier --scale 30 --ask-elsewhere`
- **Look at:** `picture.png` (the square of the training pixels sits in the middle), and the three qualities.

### Which scale between the pixels?

<!-- block: predict-run -->
In Part 2, held-out pixels scored the same at scales 10 and 30, and the gap between training and held-out quality grew with the scale until the held-out pixels collapsed at scale 80.

![The training grid of Part 3 (64 x 64, spacing 2/63) and the finer grid asked between its points (256 x 256)](theory/figures/parameterisation-grids.svg)

**Reason it out**, one step at a time:

<!-- steps -->
1. In Part 2, neighbouring training pixels were about 0.016 apart; here they are 0.032 apart. Over the distance between two training pixels, how much further does the phase of a feature turn here, at the same scale?
2. So, measured in turns between two neighbouring training pixels, scale 30 here is like which scale of Part 2? And scale 10?
3. In Part 2, held-out quality was flat from 10 to 30 and collapsed by 80. Where do your two answers fall on that curve?

- **Predict:** with scale 10, will the quality between the pixels be higher or lower than with 30? <!-- predict: choice options="higher by more than 0.5 dB; within 0.5 dB; lower by more than 0.5 dB" key="psnr.between the pixels" -->
- **Run:** `fit_image --features fourier --scale 10 --ask-elsewhere`
- **Look at:** the quality between the pixels of your two runs, side by side at the bottom of the page; then, on each card, the quality on the training grid.

<!-- block: discuss id=enlarge after=runs -->
**Question:** which scale would you choose for enlarging the picture? Why is the answer not "the one that fits the training pixels best"?

## Part 4. A prior with no data set (25 min)

### One noisy picture, four networks

<!-- block: grid id=priors each choices="much cleaner than the noisy picture, at some step; barely cleaner, under 1 dB; never cleaner" -->
Parts 2 and 3 judged a network on pixels it never saw. Here it sees every pixel, but the pixels are wrong. One noisy picture: a clean 64 x 64 picture with brightness in `[0, 1]`, plus Gaussian noise of noise level σ = 0.15, drawn independently for every pixel. A network is trained for 3,000 steps to reproduce that noisy picture and nothing else; it never sees the clean picture or any other data. The run compares the output with the clean picture at every step, and prints the best quality (PSNR against the clean picture), the step where it was reached, and the quality at the end; the noisy picture itself scores 16.9 dB.

![The clean 64 x 64 picture, never shown to the network; the noisy picture, the only target; and one row of 64 pixels of both: the clean row is flat with two jumps, the noisy one jumps at every pixel](theory/figures/parameterisation-noisy.svg)

There are four ways of producing the picture:

- `conv`: a convolutional encoder-decoder (32 channels, two poolings, two upsamplings) that turns a fixed random input into an image;
- `coordinates`: a coordinate network as in Part 2, without features;
- `coordinates-fourier`: the same with Fourier features (scale 10);
- `fixed-vector`: a multilayer perceptron that maps one fixed random vector of 64 numbers, through two hidden layers of 256 units, to all 4,096 pixels at once. Each pixel has its own weights in the last layer, and nothing in the architecture relates a pixel to its neighbours.

**Reason it out**, one step at a time:

<!-- steps -->
1. Look at the row in the figure. Seen along the picture, is the noise a slow change or a fast one? And the clean picture?
2. In Part 1, what did a plain network fit first, and what last?
3. For the fixed vector: does fitting one pixel's value move its neighbours? Can it fit the clean part of a pixel before its noise?

For each way: can its output ever be cleaner than the noisy picture it is trained on? Predict, then run it from its row. The four runs take about 5 minutes in all: queue the next row while you look at one.

| Way of producing the picture | Your prediction | What happened |
|---|---|---|
| convolutional network (`conv`) | | |
| coordinate network (`coordinates`) | | |
| coordinates with Fourier features (`coordinates-fourier`) | | |
| a network from one fixed vector (`fixed-vector`) | | |

- **Run:** `image_prior --model conv`
- **Run:** `image_prior --model coordinates`
- **Run:** `image_prior --model coordinates-fourier`
- **Run:** `image_prior --model fixed-vector`
- **Look at:** `pictures.png` of each run, and the best quality, its step and where the run ends, against the noisy picture's 16.9 dB.

<!-- block: discuss id=preference after=runs -->
**Questions:** which of the four fit some kinds of picture much sooner than others? Is that a property of convolutions? How is it related to Part 1? (The experiment with the convolutional network is the [deep image prior](theory/parameterisation.md#deep-image-prior-and-early-stopping) of Ulyanov et al., 2018.)

<!-- block: discuss id=stopping after=runs -->
**Question:** the run found the best step by comparing each output with the clean picture. With a real noisy photograph you do not have it. How would you decide when to stop training (early stopping)?

<!-- block: read -->
**If you have time, or at home.** Add `--noise-kind smooth` to the four commands: the same noise, blurred into blobs 8 pixels wide. Does stopping early still clean the picture? What kind of picture did the three networks fit first all along?

## Part 5. A shape and its gradient (25 min)

### Known distances

<!-- block: predict-run -->
A shape can be stored as a function: its [signed distance function](theory/parameterisation.md#signed-distance-functions) (SDF), whose value at a point is the distance to the boundary of the shape, negative inside and positive outside. Here the shape is a keyhole: a disc joined to a square, inside the square `[-1, 1]^2`.

![Left: the keyhole shape and 2,000 random points coloured by their signed distance, blue inside and red outside. Right: points on the boundary only, each with the value 0](theory/figures/parameterisation-keyhole.svg)

The network (three hidden layers of 64 units) is given the 2,000 points of the left panel with their signed distance and trained for 2,000 steps on the absolute error. `--penalty w` adds the [eikonal regulariser](theory/parameterisation.md#the-eikonal-equation) of Gropp et al. (2020): `w` times the mean of `(|∇f(p)| - 1)^2` over random points `p` of the square, where `∇f(p)` is the gradient of the network's output `f` with respect to its input, computed by autograd. It asks for a gradient of length 1 everywhere, which a true distance function has (the derivation at the end shows why). The run prints the error against the true distance, the mean length of `∇f`, the share of points where that length is within 5% of 1, and the share of points the network calls inside (output below 0) against the true share. Two more lines: the error if the sign is ignored, and how well the direction of `∇f` agrees with the true one near the boundary (1 is perfect).

- **Run:** `fit_sdf --shape keyhole`
- **Run:** `fit_sdf --shape keyhole --penalty 0.1`
- **Look at:** `distance.png` of each run: the true distance, the network's, and where the network says inside (blue). Then the printed lines: in which run is the length of `∇f` closer to 1, at more points? Did asking for it make the error against the true distance worse?

### Only the boundary

<!-- block: predict-run -->
Now the network is given only points **on** the boundary (the right panel of the figure), each with the value 0, and nothing else.

![Points on the boundary of the keyhole, each with the value 0](theory/figures/parameterisation-keyhole.svg)

**Reason it out**, one step at a time:

<!-- steps -->
1. Which simple function is 0 at every training point?
2. With the regulariser, the gradient must have length 1. Is that function still allowed?
3. A function that is 0 on the boundary and changes at rate 1 as you move away from it: the distance to the boundary with a sign (negative on one side, positive on the other), or without one (positive on both sides). Without a sign, the output makes a V across the boundary: its slope jumps from -1 to +1 there. The network's activation, SiLU, is smooth: what happens to the length of its gradient where it has to round off that V?
4. Do the boundary points say which side is inside?

- **Predict:** given only points on the boundary, with distance 0, what will the network learn? <!-- predict: choice options="the true distance; zero everywhere; the right size with the wrong sign in places" -->
- **Run:** `fit_sdf --shape keyhole --surface-only`
- **Predict:** with the eikonal regulariser of weight 0.1 as well, what will the output be? <!-- predict: choice options="a distance with a sign: below 0 on one side of the boundary, above on the other; a distance without a sign: above 0 on both sides; still near zero everywhere" -->
- **Run:** `fit_sdf --shape keyhole --surface-only --penalty 0.1`
- **Look at:** `distance.png` of the two runs (inside is blue in all three panels), and the share of points called inside against the true share. Which side did the network call inside? Nothing in the data said.
- **Then:** `fit_sdf --shape keyhole --surface-only --penalty 1`. The same with ten times the weight: look at the right panel of its `distance.png` and its share of points called inside.

<!-- block: discuss id=surface_only after=runs -->
**Questions:** what did the network learn from boundary points alone, and why is that a correct answer to what it was asked? What in the data says which side is inside? With weight 1, did the network still call the right region inside? What does that say about what decides the sign?

## One derivation: why does a distance function have a gradient of length 1?

Work this out on paper, after the lab if you run out of time. This is the property that the eikonal regulariser of Part 5 asks for.

<!-- block: derive id=derivation -->
The signed distance to a circle of radius `r` around the origin is `d(p) = |p| - r`.

![The signed distance function of a circle as a colour map, negative inside and positive outside, with its level lines, the boundary drawn thick, and arrows at eight boundary points](theory/figures/parameterisation-sdf.svg)

1. Compute its gradient with respect to `p`, and the length of that gradient. At `p = (3, 4)` with `r = 1`, what are `d(p)` and its gradient there?
2. Now any shape. Stand at a point outside it and walk a short distance `s` straight away from the nearest point of the boundary. By how much does the distance change? In any other direction, can it change by more than `s`?
3. Conclude what the length of the gradient must be, and where the argument fails.

## Closing check (10 min)

<!-- block: quiz id=closing -->
1. A plain network fitting a signal with slow and fast components learns: (a) both at the same rate, since both are in the loss; (b) the fast one first, since its error is larger; (c) the slow one first, the fast one late or never; (d) neither, at this learning rate. [Part 1]
2. An image fitted with Fourier features scores 20 dB on training pixels and 3 dB on held-out pixels. The frequency scale is: (a) too low; (b) too high; (c) right; (d) irrelevant. [Part 2]
3. A convolutional network is trained to reproduce one noisy image and nothing else. Run to convergence, it returns: (a) the noisy image it was trained on; (b) the clean image; (c) a blank image; (d) random noise. [Part 4]
4. A network that outputs every pixel of a picture separately, from one fixed vector, is trained on a noisy picture. Early in training its output is: (a) much cleaner, since stopping early removes noise; (b) the clean picture, since noise is fitted last; (c) blank, since it starts near zero; (d) barely cleaner, by a fraction of a decibel. [Part 4]
5. A coordinate network with Fourier features at a large scale fits the training grid best. To enlarge the picture you should: (a) take that scale, since it fits the grid best; (b) take a smaller scale, judged between the pixels; (c) take the largest scale, since it holds most detail; (d) use no features, since they add noise. [Part 3]

## Optional modules (about 25 min each)

- **M1. Sine activations.** A [SIREN](theory/parameterisation.md#siren) (Sitzmann et al., 2020) is a coordinate network whose activation is `sin(w0 x)`, with an initialisation designed for it. Run `fit_image --features sine --scale 15`, and other values of `--scale`. In a SIREN, what plays the role of the frequency scale of the Fourier features?
- **M2. Thinking in steps.** A [weight-tied recurrent network](theory/parameterisation.md#weight-tying-and-looped-networks), also called a looped network, applies one block again and again with the same weights. Sharing the block is also an assumption: the same operation, repeated.
  - The task is prefix parity: for a string of bits, output at every position whether the number of ones so far is odd.
  - The shipped weight-tied models (`long`, `long-other-seed`, `short`, `plain-loss`) were trained on strings of 32 bits with 30 iterations of the block. `untied` has 20 different blocks, one per iteration, and was trained on 16 bits.
  - `long`, `long-other-seed` and `short` were trained with the progressive loss of Bansal et al. (2022): run the block a random number of iterations without gradient, then a few more with gradient, and ask for the answer there, so that the block learns to improve whatever state it is handed (`progressive_loss` in `dllabs/recursive/thinker.py`). `plain-loss` was trained only on the answer after the last iteration.
  - `short` and `plain-loss` had the same 2,000 training steps; `long` and `long-other-seed` are one recipe with 10,500 training steps and two seeds.
  - In the commands below, `--steps` is the number of iterations of the block.
  - `python -m dllabs.labs.thinking.prefix_sums --model untied --length 16`, then `--length 24`: twenty different blocks. Can it be run for more iterations than it has blocks?
  - `python -m dllabs.labs.thinking.prefix_sums --model long --length 64 --steps 30 45 100 300`: one block, applied as often as you like. How many iterations do 64 bits need?
  - The same with `--model long-other-seed`, `--model short` and `--model plain-loss`. What decides whether running far more iterations than needed is harmless?
- **M3. Read the headline.** No code. Read the abstract of "Less is More: Recursive Reasoning with Tiny Networks" (Jolicoeur-Martineau, 2025), which introduces the Tiny Recursive Model, a small network applied again and again to its own output, a relative of the looped network of M2. What does the comparison with large language models leave out?
- **M4. A picture that grows.** A grid of cells, one small rule shared by all cells, one live cell in the middle: a neural cellular automaton (read `dllabs/automata/neural_ca.py`). It is a convolutional network applied to its own output again and again, like the model of M2; one application is a tick.
  - `grow --rule grown` loads a rule trained to show a digit 32 to 48 ticks after the start. First predict: what does it show after 200 ticks, which training never asked about? What if half the picture is erased?
  - Run `grow --rule grown --keep-going --damage` and look at `growth.png`.
  - Then `grow --rule persistent --keep-going --damage`, a rule that was also trained from grown and from damaged grids.
  - Where is the picture stored? Compare with what decided, in M2, whether running too many iterations was harmless.

## Names you will meet (no experiments)

- **Deep equilibrium models** (Bai, Kolter and Koltun, 2019) take the looped network of M2 to its limit: they apply one block until the output stops changing, a [fixed point](theory/parameterisation.md#fixed-points), and compute the gradient at that fixed point directly, by implicit differentiation, instead of backpropagating through the iterations.
- **Neural radiance fields** (NeRF, Mildenhall et al., 2020) store a 3-D scene as a coordinate network from position and viewing direction to colour and density; **3D Gaussian splatting** (Kerbl et al., 2023) stores it as many 3-D Gaussians. Both are fitted to photographs through a differentiable renderer. The lab "Differentiate the program" builds both in two dimensions.
