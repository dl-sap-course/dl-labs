# Gradients beyond training

Automatic differentiation computes the gradient of a scalar, such as a loss, with respect to any tensor the computation started from. Training uses one case: the loss with respect to the weights. This lab uses others. The gradient with respect to the input is used to attack a classifier and to visualise what it responds to; the gradient with respect to the weights is used to recover private training images; a gradient placed inside the loss is used as a regulariser.

![Which gradient each part takes and what it is used for: Part 1, the input image, to attack the classifier; Part 2, the input image, to draw what it scores highest; Part 3, the weights sent by a client, to recover the client's images; Part 4, the input inside the loss, to train a smoother classifier; Part 5, the weights one example at a time, to find wrong labels](theory/figures/gradients-map.svg)

Background and the standard names of everything used here are in the [theory note](theory/gradients.md) (the *Theory* button on the page).

**Responsible use.** Attacks, inversion and leakage are how robustness and privacy claims are tested. Here they are applied only to small models that you train or are given.

A small digit classifier (two convolutional layers and one linear layer, 96% accurate on test digits) is shipped. All commands start with `python -m dllabs.labs.gradients.`

**If the session is 2 hours:** Warm-up (10 min), Part 1 (40), Part 3 (25), Part 4 (25), closing check (10). In class the cards marked **Extra** are skipped first. **Leave for later or for home:** Part 2 (activation maximisation, which lecture 9.4 shows), Part 5 (gradients as data), and the coding challenge. The handout below is longer than one session on purpose.

**If you come to this lab after the session's first lab (about 30 min):** the warm-up; in Part 1, the two ten-step runs and the page *Inside the square* (the one-step curve is on the lecture's slide); then Part 4. Everything else is for home.

## Warm-up (10 min)

### Which way raises the loss?

<!-- block: by-hand id=warmup fields="gradient, first entry; gradient, second entry; new input, first entry; new input, second entry" -->
Logistic regression with weights `w = (2, -1)`, no bias, input `x = (1, 1)` and label 1. Its prediction is the probability of label 1, `p = sigmoid(w · x) = sigmoid(1) ≈ 0.73`, and its loss is `-log p`.

![Logistic regression with w = (2, -1) in the plane of its two inputs: the probability p as colours, the line p = 0.5, the input x = (1, 1) and the square of side 1 around it in which x may move](theory/figures/gradients-warmup.svg)

1. For this model the gradient of the loss with respect to the **input** `x` is `(p - y) w`. What is it?
2. Each input may move by at most 0.5. Move each by 0.5 in the direction that **raises** the loss, using only the sign of its entry of the gradient. What is the new input?

### Watch it

<!-- block: explore widget=fgsm_square after=warmup -->
The figure computes the loss at the four corners of the square. Tick *draw the gradient*, then move the budget ε from 0 to 1.

<!-- block: discuss id=warmup_corner after=warmup -->
**Questions:** is the corner the gradient's signs point to always the one with the highest loss, whatever ε? Why must the highest loss of the square be at a corner, for this model? By how much does `w · x` fall at that corner, as a function of ε, and from which ε on does the prediction change?

## Part 1. Sensitivity and attack (40 min)

### One step, a whole curve

<!-- block: sweep -->
An [adversarial example](theory/gradients.md#adversarial-examples-and-threat-models) is an input changed slightly so that the classifier gets it wrong. Here every pixel of every test image may be changed by at most ε, the perturbation budget (`--budget`), in the direction that raises the loss: the warm-up's square, in 784 dimensions. Pixels go from 0 to 1. The attack takes one step, `x + ε sign(∇_x L)`, as you did in the warm-up: the [fast gradient sign method](theory/gradients.md#fgsm-and-pgd) (FGSM; Goodfellow et al., 2015).

![Two pixels of an image: the square of all changes within ε of each pixel, the circle of changes of length ε, the gradient of the loss, and where one step lands in each](theory/figures/gradients-threat-model.svg)

Lecture 9.4 (*Adversarial examples*, the slide *The fast gradient sign method*) drew this attack's curve for the lecture's convnet (two convolutions and two fully connected layers, trained 3 epochs on MNIST, 99% right on clean test digits): 99, 96, 91, 68, 34, 17 and 6% at ε = 0, 0.02, 0.05, 0.1, 0.15, 0.2 and 0.3, on 2,000 test digits. Here the class draws the same curve for the lab's classifier, trained for 400 steps of 64 images drawn from 10,000 training digits, and 96% right on clean digits, on 1,000 test digits. In class each pair runs one ε and the class puts the curve together; working ahead of the class, run at least 0.1 and 0.2.

- **Predict:** the lab's classifier is less accurate on clean digits than the lecture's. At ε = 0.1 and 0.2, will it keep more or less accuracy under attack than the lecture's 68% and 17%? <!-- predict: choice options="more at both; less at both; more at 0.1, less at 0.2; less at 0.1, more at 0.2" -->
- **Class sweep:** `attack --budget b`, with b one of 0, 0.02, 0.05, 0.1, 0.15, 0.2 or 0.3, one budget per pair.
- **Look at:** your accuracy next to the lecture's at the same ε, and `example_0.png`: can you see the change?

### One step or ten?

<!-- block: predict-run -->
FGSM takes one step of size ε. With `--steps 10` the attack takes ten steps of size ε/4 instead, and after each step clips every pixel back to within ε of the original and to [0, 1]. This is projected gradient descent (PGD; Madry et al., 2018), here started from the original image. Lecture 9.4, *Stronger attacks, and attacks that transfer*, calls it the standard attack, and Lecture 9 notes, §4.2, "the standard strong attack": ten steps should leave fewer images right than one. The two runs check that on the lab's classifier. The lecture gives no numbers for it; the question here is at which budget the extra steps gain most.

**Reason it out**, one step at a time:

<!-- steps -->
1. In the warm-up the loss grew steadily along the line from `x` to the corner, so the corner was the worst change in the square. That holds for any loss that is linear in the input (the linear argument of Lecture 9 notes, §4.2): ten smaller steps could not do better.
2. A network's loss is not linear in the input: it bends. Between the image and the edge of a square twice as wide, does it bend more or less?
3. Where does the one step's linear guess miss more, and leave more for ten smaller steps to find?

- **Predict:** compared with one step, will ten steps take away more percentage points of accuracy at ε = 0.1 or at ε = 0.2? <!-- predict: choice options="more at 0.1; about the same at both; more at 0.2" -->
- **Then:** `attack --budget 0.1 --steps 10`
- **Then:** `attack --budget 0.2 --steps 10`
- **Look at:** each result next to the class curve's one-step accuracy at the same ε. Fewer right, as the lecture says? By how many points at each budget?

### Inside the square

<!-- block: explore widget=one_or_ten after=runs -->
The same two attacks on two pixels, with a toy loss that bends. Move the budget from 0.05 to 0.5 and compare where the one step lands (vermillion), where the ten steps end (green) and where the highest loss of the square is (×).

<!-- block: discuss id=report after=runs -->
- **Question:** the lab's classifier is less accurate on clean digits, yet it keeps more under attack. Name two differences between the two classifiers that could explain it. Which one it is has not been settled here: it would take more runs than this lab makes.
- **Question:** at which budget did the ten steps gain most over one step? Connect it to your reasoning and to the figure.
- **Audit:** a report says "our model keeps 37% accuracy under attack at budget 0.2". What should it have said?

### Code it: the ten-step attack

<!-- block: implement id=my_attack file=my_lab/my_attack.py -->
**Write the attack yourself (18 min).** In `my_lab/my_attack.py`, write the ten-step attack of the page *One step or ten?* as a function `attack(model, images, labels, budget)` that returns the attacked images. The checker's first run writes a starter there: the one-step attack, with a function `loss_gradient` that you can reuse. Change it into ten steps of size `budget / 4`, each followed by the [projection](theory/gradients.md#fgsm-and-pgd): every pixel is brought back to within `budget` of the original image, then into [0, 1]. The checker attacks the 1,000 test digits of `attack` at budgets 0.1 and 0.2 and checks three things: that no pixel moved by more than the budget, that every pixel is still between 0 and 1, and that your attack leaves at most 1 point more of the digits right than the lab's ten steps.

Write the projection in two lines, one for each condition, and run the checker once without the second line.

- **Predict:** without the clip to [0, 1], will your attack leave more or fewer digits right at budget 0.1 than the lab's ten steps? <!-- predict: choice options="more; about as many; fewer" -->
- **Run:** `python -m dllabs.tools.check_attack my_lab/my_attack.py`, on the starter, then without the clip to [0, 1], then with it.

<!-- block: discuss id=my_attack_why after=runs -->
**Questions:** without the clip, your attack changed more answers. What did it use that a test image can never contain? Which of the checker's lines would a report of attacked accuracy have to state, so that its number can be compared with another? With both lines, your attack leaves the same digits right as the lab's: why is that to be expected?

### Extra: a stronger attack

<!-- block: implement id=stronger_attack file=my_lab/my_strong_attack.py -->
The accuracy an attack leaves is an upper bound: some other change within the budget may still break a digit the attack missed. Write an attack that leaves at least 2 points fewer digits right than the lab's ten steps at budget 0.2, with the same budget and valid pixels. Start from a copy of your `my_attack.py`. Things to try: more steps, each smaller; a random start inside the box, several times, keeping for each digit an attempt that broke it (Madry et al., 2018, start from a random point); a different quantity to climb, such as the margin, the largest other logit minus the right one. The checker prints how long your attack took.

- **Run:** `python -m dllabs.tools.check_attack my_lab/my_strong_attack.py --stronger`

<!-- block: discuss id=stronger_bound after=runs -->
**Question:** what did your attack do to the upper bound at 0.1, and at 0.2? At which budget did the lab's ten steps leave more to find? To know the accuracy under every change within the budget, what would you need besides a better attack?

## Part 2. The image the classifier scores highest (13 min)

### Ten logits

<!-- block: explore widget=softmax_gap -->
The softmax turns the ten logits of the classifier into probabilities. Here one logit is larger than the nine others by a gap you choose. Find the gap that gives the largest class 90%, and the gap that gives it 99%: you will need them on the next page.

### Start from noise

<!-- block: predict-run -->
[Activation maximisation](theory/gradients.md#activation-maximisation) starts from grey noise and changes the **image** by gradient ascent until the classifier gives one class a probability close to 1. `--smoothness` adds a penalty on the differences between neighbouring pixels (a total variation regulariser), with the given weight.

Lecture 9.4, *What our MNIST network "imagines"*, did this on the lecture's convnet: without an image prior, textures of strokes; with one, smoother blobs, some vaguely digit-like. The two runs check it on the lab's classifier, for the target class 3. Each run also gives the classifier a plain grey image, every pixel 0.5, and prints the class it picks and how confident it is. The lecture does not show that.

**Reason it out**, one step at a time:

<!-- steps -->
1. In training the loss only ever saw digits. What did it ask of the network's answer on an image that is no digit?
2. On the previous page: how large a gap between the largest logit and the others gives one class 90%?
3. Is there anything that would make the ten logits of a grey image equal?

- **Predict:** on the plain grey image, will the classifier spread its probability over the ten classes or put most of it on one? <!-- predict: choice options="about 10% on each; most on one class" -->
- **Run:** `visualise --target 3`
- **Run:** `visualise --target 3 --smoothness 8`
- **Look at:** `image.png` of each against the slide, then the last line of the output, then any pictures your instructor may show from a network trained on photographs.

<!-- block: discuss id=confident_set -->
- **Question:** how large is the set of images the classifier is confident about, compared with the set of real digits?

## Part 3. What a gradient gives away (25 min)

### What a client sends

In [federated learning](theory/gradients.md#gradient-inversion-in-federated-learning), each client computes a gradient on its own private data and sends only the gradient to a server. Recovering the data from such a gradient is called gradient inversion.

![A client passes its private images through the shared network and sends only the gradient of the loss for the weights; an attacker starts from random images, computes their gradient with the same network, and changes the images until the two gradients match](theory/figures/gradients-leak-setup.svg)

<!-- block: by-hand id=leak_by_hand fields="x, first entry; x, second entry; x, third entry" -->
**By hand.**

1. One example passes through a linear layer `z = W x + b`. Call `δ` the gradient of the loss with respect to `z`. Then row `i` of the gradient for `W` is `δ_i x`, and the gradient for `b` is `δ`. With `δ = (0.2, -0.5)` and the first row of the weight gradient equal to `(0.6, 0.2, 0.8)`, what was `x`?
2. With a cross-entropy loss, the gradient with respect to the logits of the last layer is `δ = p - onehot(label)`, with `p` the vector of predicted probabilities. Every entry is positive except one. Which?

### One image, then eight

<!-- block: predict-run -->
The network here is an untrained one with one hidden layer: 784 inputs, 128 hidden units, 10 logits. Unless an option changes it, the hidden units use the sigmoid activation, the attacker knows the labels, and the batch holds images of different digits. First one image, read straight off the gradient with no optimisation, as in your by-hand answer. Then a batch of 8: the attacker of the figure starts from random images and adjusts them with Adam for 600 optimisation steps, until the gradient they produce matches the shared one in squared distance (Zhu et al., 2019, "Deep Leakage from Gradients"). Quality is the [PSNR](theory/gradients.md#psnr) between each private image and the closest recovered one, `10 log10(1 / MSE)` in decibels (dB) for pixels in [0, 1]; a uniform grey image at the digits' mean brightness scores about 10 dB. The script counts an image as recognisable above 20 dB.

- **Run:** `leak --batch-size 1 --exact`
- **Predict:** of the 8 images of the batch, what fraction will be recognisable? <!-- predict: number key=recognisable_share scale=100 unit=% -->
- **Run:** `leak --batch-size 8`

<!-- block: discuss id=batch_formula after=runs -->
- **Question:** the batch of one was read straight off the gradient; the batch of 8 needed 600 optimisation steps. Lecture 4 notes, §3.3, write the weight gradient of a linear layer on a batch as a sum over its examples. Why can the formula of the batch of one not separate a batch?

### Two images in one gradient

<!-- block: explore widget=mixed_gradient after=batch_formula -->
One unit of a linear layer and a batch of two 7 × 7 images, A and B. Each example has its own `δ` for the unit; the layer's gradients are the sums over the batch. The third picture divides the weight-gradient row by the bias gradient, the recipe of your by-hand answer. Start with a batch of one, then give B a `δ` of its own.

<!-- block: discuss id=mixed after=batch_formula -->
**Question:** with both values of `δ` positive, what does the recipe return? Set them to 0.6 and -0.6: what happens, and why? The `δ` of an example is `p - onehot(label)` passed back through the layers above: which example of a batch does the recipe show most of?

### What makes recovery hard?

<!-- block: grid id=knobs each choices="all recognisable; some; none" -->
**Design the experiment:** each pair picks one setting and runs it with two numbers of optimisation steps, 600 and 12,000 (the long run takes about a minute). Predict your setting's two rows first; copy the other rows from the pairs that ran them. Each row asks how many of the recovered images will be recognisable.

| Setting, number of optimisation steps | Your prediction | What happened |
|---|---|---|
| Labels repeat within the batch of 8, 600 steps | | |
| Labels repeat within the batch of 8, 12,000 steps | | |
| Labels unknown to the attacker, 600 steps | | |
| Labels unknown to the attacker, 12,000 steps | | |
| ReLU in place of the sigmoid, 600 steps | | |
| ReLU in place of the sigmoid, 12,000 steps | | |
| Batch of 32, labels repeat, 600 steps | | |
| Batch of 32, labels repeat, 12,000 steps | | |

- **Run:** `leak --batch-size 8 --repeat-labels --steps 600`
- **Run:** `leak --batch-size 8 --repeat-labels --steps 12000`
- **Run:** `leak --batch-size 8 --unknown-labels --steps 600`
- **Run:** `leak --batch-size 8 --unknown-labels --steps 12000`
- **Run:** `leak --batch-size 8 --activation relu --steps 600`
- **Run:** `leak --batch-size 8 --activation relu --steps 12000`
- **Run:** `leak --batch-size 32 --repeat-labels --steps 600`
- **Run:** `leak --batch-size 32 --repeat-labels --steps 12000`
- **Look at:** in `recovered.png`, which digits can you read? Do they all score above 20 dB? What does the threshold decide?

<!-- block: discuss id=knobs_q after=knobs -->
- **Question:** which settings defeated this attack within 12,000 steps, and which only slowed it? What would you have concluded from the 600-step runs alone?

## Part 4. A gradient inside the loss (25 min)

### The penalty

<!-- block: by-hand id=penalty_by_hand fields="the derivative, at x = 2" -->
**By hand.** `f(x) = x^3`. A penalty on the squared derivative is `(3 x^2)^2 = 9 x^4`. What is **its** derivative at `x = 2`? Computing it needs the second derivative of `f`: to descend on a penalty built from a derivative, the optimiser needs a second-order quantity.

<!-- block: read -->
The script `penalty_buggy` trains the digit classifier with an extra term in the loss: the squared L2 norm of the gradient of the loss with respect to the input, `‖∇_x L‖^2`, averaged over the batch and multiplied by a weight. This is [input-gradient regularisation](theory/gradients.md#input-gradient-regularisation-and-double-backpropagation), trained by double backpropagation (Drucker and LeCun, 1992). With a small input gradient, a small change of the input changes the loss less: the attacks of Part 1 should gain less.

![The loss of an image is differentiated once for the input, the squared size of that gradient is the penalty, and the total, loss plus weight times penalty, is differentiated a second time for the weights](theory/figures/gradients-double-backprop.svg)

### Two runs

<!-- block: predict-run -->
Each run trains for 400 steps (about a minute), prints the accuracy on clean images and under the attacks of Part 1, and draws them in `accuracy.png`.

- **Predict:** compared with weight 0, what will weight 10 do to the accuracy under PGD with ten steps at ε = 0.2? <!-- predict: choice key="ten steps, budget 0.2" options="higher; the same; lower" -->
- **Run:** `penalty_buggy --weight 10`
- **Run:** `penalty_buggy --weight 0`

<!-- block: diagnose id=fix file=src/dllabs/labs/gradients/penalty_buggy.py after=runs -->
- **Diagnose:** the two runs give the same accuracies (on a GPU they may differ by a few points, as two runs of the same command do there). No error, no warning. **Two** things are wrong in the training loop of `src/dllabs/labs/gradients/penalty_buggy.py`; each alone makes the penalty useless. Find and fix both in the file, then run the two cards above again. Different numbers are not enough: fixing only one flaw also changes them a little. With both fixed, weight 10 keeps about 30% or more of the digits under ten steps at ε = 0.2, where weight 0 keeps about 6%. Stuck on the second? Print the penalty for a batch of 64 and for a batch of 8: how does it change?

<!-- block: discuss id=diagnosis -->
- **Write down** the two flaws and how you found each one: what did you print or compare? Which arrow of the figure on the previous page was missing?

### The fixed penalty

<!-- block: predict-run after=diagnosis -->
`penalty` is the same training with both flaws fixed; use it if your own fix is not finished, and compare it with yours.

- **Predict:** as the weight grows from 0 to 10, what happens to the accuracy under PGD with ten steps at ε = 0.2? In your reason, say also what you expect on clean images. <!-- predict: choice key="ten steps, budget 0.2" options="rises; stays; falls" -->
- **Run:** `penalty --weight 0`
- **Run:** `penalty --weight 1`
- **Run:** `penalty --weight 10`
- **Look at:** the three `accuracy.png` side by side: which bars moved, and which did not?

<!-- block: discuss id=defence after=runs -->
- **Question:** is the penalty a defence? What did it cost? Lecture 9.4, *Robustness has a price*, says that adversarially trained models are usually less accurate on clean data: does the penalty pay that price at weight 1, and at weight 10? Part 1 taught you to distrust a weak attack: what would you run before you believed it?

## Part 5. Gradients as data (15 min)

### Suspects

<!-- block: predict-run -->
5% of the training labels have been replaced by wrong ones. A classifier is trained on them. Then, for each training example, the script computes the L2 norm of the gradient of that example's loss with respect to the weights of the output layer, ranks the examples by it, and looks at as many top suspects as there are wrong labels.

- **Predict:** what fraction of the top suspects will have a wrong label? Picking at random would find 5%. <!-- predict: number key=share_of_suspects_with_wrong_label scale=100 unit=% -->
- **Run:** `find_mislabelled`
- **Look at:** `top_suspects.png`: would you have given these digits the label they were given? Are some of them hard to read even with the true label?

<!-- block: discuss id=one_example -->
- **Question:** what does the gradient of a single example tell you about that example?

### Loss or gradient?

<!-- block: explore widget=suspect_bounds after=one_example -->
The script also ranks the examples by their loss alone, with no gradient. Let `p_y` be the probability the network gives to the label: the loss is `-log p_y`. The output-layer weight gradient of one example is `(p - onehot(y)) h^T`, with `h` the features entering the last layer, so its norm is `|p - onehot(y)| |h|`. The figure draws `|p - onehot(y)|` against `p_y`, for the two extreme ways the rest of the probability can be spread, with the loss on the right axis.

<!-- block: discuss id=loss_vs_gradient after=one_example -->
- **Question:** which of the two rankings found more of the wrong labels (the last lines of the output), and why? Use the figure: between which two multiples of `1 - p_y` does `|p - onehot(y)|` stay? What does the other factor, `|h|`, have to do with the label?

## One derivation: why can the input be read off the gradient of a linear layer?

<!-- block: derive id=derivation -->
Work this out on paper, after the lab if you run out of time. Steps 1 and 2 explain the exact recovery of Part 3; step 3 gives the formula of the warm-up.

One example `x` passes through `z = W x + b`, and the loss `L` depends on `z`. Write `δ_i` for the derivative of `L` with respect to `z_i`.

1. `z_i = sum_j W_ij x_j + b_i`. Compute the derivative of `L` with respect to `W_ij` and with respect to `b_i`, using the chain rule.
2. Divide one by the other. What do you get?
3. For logistic regression with `p = sigmoid(w · x)` and the loss `-log p` for label 1, show that the gradient with respect to `x` is `(p - 1) w`.

## Closing check (10 min)

<!-- block: quiz id=closing -->
1. To find which pixels an attack should change, and in which direction, you need the gradient of the loss with respect to: (a) the weights; (b) the labels; (c) the learning rate; (d) the input. [Part 1]
2. A model keeps 80% accuracy against a one-step attack at some budget ε. Against ten smaller steps at the same ε its accuracy will most likely be: (a) higher; (b) the same; (c) lower; (d) undefined. [Part 1]
3. One example passes through a linear layer with a bias. From the weight and bias gradients of that layer you can recover, when the bias gradient is not zero: (a) the layer's input exactly; (b) nothing; (c) only the label; (d) the whole training set. [Part 3]
4. A gradient penalty is added and training behaves exactly as before. The most likely cause: (a) the penalty weight was so large that it swamped the loss; (b) the inner gradient was computed without a graph of its own; (c) the model was already robust before the penalty; (d) the batch was too small for the penalty to matter. [Part 4]
5. An attacker who matches gradients recovers no recognisable image after 600 optimisation steps. You may conclude: (a) the shared gradient carries no information about the images; (b) the data are safe from any attacker; (c) only that this attack failed within 600 steps; (d) the batch was too large to attack. [Part 3]

## Coding challenge: a lower bound (optional, about 60 min)

### Push a box through the network

<!-- block: implement id=my_bounds file=my_lab/my_bounds.py -->
An attack can only show that some digits break. To show that a digit cannot break, at a given budget, you need a [certificate](theory/gradients.md#certified-robustness-and-interval-bound-propagation). Interval bound propagation pushes the box of all allowed images through the network one layer at a time: each layer gets a box of inputs, every input between `lo` and `hi`, and must return a box that holds every output it can produce. Write it as `through_layer(layer, lo, hi)` in `my_lab/my_bounds.py`, for the five kinds of layer of the shipped classifier: `Conv2d`, `ReLU`, `MaxPool2d`, `Flatten` and `Linear`. Do not open `dllabs/grads/bounds.py` before your rule passes: it holds the answer.

The checker pushes the box of 200 test digits through the network with your rule, at budgets 0.01 and 0.05, and checks two things at every layer. It checks that no image inside the box (random ones, corners of the box, attacked ones) gives an output outside your box, and that your box is no wider than the smallest one. Then it prints, at budgets 0.005, 0.01, 0.02 and 0.05, the accuracy your boxes certify next to what the ten-step attack leaves. A digit is certified when the lowest value its right logit can take is above the highest value of every other logit. The starter passes the two ends of the box through every layer, `layer(lo), layer(hi)`. That is right for a layer whose outputs never decrease when an input increases. For `Linear` and `Conv2d`, whose weights can be negative, split the box into its centre and its half-width: which of the two goes through the layer as usual, and the other through what?

- **Predict:** with the starter's rule, at which kinds of layer will the checker find an image whose output leaves the box? <!-- predict: choice multi options="Conv2d; ReLU; MaxPool2d; Flatten; Linear" -->
- **Run:** `python -m dllabs.tools.check_bounds my_lab/my_bounds.py`, on the starter, then until your rule passes both checks.
- **Look at:** the table: at each budget, what the attack leaves and what your boxes certify. The robust accuracy lies between the two columns.

<!-- block: discuss id=bounds_gap after=runs -->
**Question:** at which budget are the two columns furthest apart? From this table alone, can you tell whether the classifier is fragile there or the bound is loose? What would decide it?

### A tighter certificate

<!-- block: implement id=my_certify file=my_lab/my_bounds.py -->
Your certificate compares the lowest value of the right logit with the highest value of each other logit, as if the two could reach their extremes on different images. They cannot: both are computed from the same input `h` of the last layer, `logit_c = w_c · h + b_c`. The margin `logit_y - logit_c = (w_y - w_c) · h + (b_y - b_c)` is one linear function of `h`, and its lowest value over the box of `h` can be computed directly (Gowal et al., 2018). Add a function `certify(model, images, labels, budget)` to `my_lab/my_bounds.py` that returns True for each digit whose margins over every other class have a lowest value above 0. `model` is an `nn.Sequential`, so `list(model)[-1]` is its last layer. The checker then adds two checks: no certified digit is misclassified, before or after the ten-step attack, and your function certifies at least as many digits at budget 0.02 as this bound on the margins.

- **Predict:** at budget 0.02, how will the number of digits certified by the margins compare with your first certificate? <!-- predict: choice options="the same; a few points more; at least twice as many" -->
- **Run:** `python -m dllabs.tools.check_bounds my_lab/my_bounds.py`
- **Then:** `python -m dllabs.tools.check_bounds my_lab/my_bounds.py --checkpoint ibp_classifier.pt`, the classifier trained with the bound in its loss (M9).

<!-- block: discuss id=certify_report after=runs -->
**Questions:** what did training with the bound change in the table? The checker catches a certificate that claims a digit the attack breaks. Can any test show that a certificate is right? What must a paper that reports certified accuracy say about how its bound is computed?

## Optional modules (about 25 min each)

- **M1. How sharp is the minimum?** `curvature`. It computes the sharpness of the trained classifier: the largest eigenvalue of the Hessian of the loss with respect to the weights. The Hessian of this classifier would have 400 million entries. It is found with two ideas of the lectures: a Hessian-vector product from two calls to `torch.autograd.grad`, at about the cost of two gradients (Lecture 4 notes, Exercise 5), and the power iteration, which Lecture 11 notes, §3.5, use for the largest singular value of a weight matrix. Read `hessian_vector_product` and `largest_curvature` in `dllabs/grads/double_backprop.py` to see them together. **Predict:** with `--iterations 5` in place of the default 20, will the printed curvature be larger, about the same, or smaller? The estimate is `v · H v` for the current unit vector `v`: can it ever exceed the largest eigenvalue? Then `curvature --iterations 5`.
- **M2. Learn the learning rate.** `learn_lr`, and `--start 0.6`. It uses a different problem, a small least-squares regression, not the digit classifier. What is being differentiated, with respect to what?
- **M3. Does the map explain the model?** `saliency_check`. A [saliency map](theory/gradients.md#saliency-maps-and-their-sanity-checks) is the absolute gradient of a class's logit with respect to the input pixels (Simonyan et al., 2014); it is the "sensitivity" picture of Part 1. The script compares maps by rank correlation (1, the same ranking of pixels; 0, unrelated), as in the sanity checks of Adebayo et al. (2018). Lecture 9.3, *Sanity check: randomize the weights*, shows the plain gradient turning to noise when the weights are random, while guided backpropagation still draws the digit; the line "all weights random" checks the first half on the lab's classifier.
  - The run also tests a map the slide does not: gradient × input (Lecture 9 notes, §3.2), the gradient multiplied pixel by pixel by the image.
  - Reason it out first: what is gradient × input on a black background pixel, whatever the weights? Which pixels are left that could differ between two models? **Predict** the rank correlation between the gradient × input maps of the trained and of the untrained classifier: low, like the plain gradient in the line "all weights random", or near 1? Then look at the last line of the output. Does gradient × input pass the test?
- **M4. Invert the features.** `invert_features`. Feature inversion starts from noise and changes an image until its activations at one layer match those of a real digit (Mahendran and Vedaldi, 2015). How much of the image survives at each depth? The ten logits are enough to classify the digit; are they enough to reconstruct it?
- **M5. A real image network (GPU).** `visualise_pretrained`, and `--no-prior`. Activation maximisation on a ResNet-18 trained on ImageNet; `--no-prior` removes the smoothness penalty and the random shifts. Needs `pip install torchvision`; easiest on Colab.
- **M6. A network that writes weights.** `hypernetwork`: a small target network with 49 weights can fit any curve `a sin(x + shift)` if trained on it. A second network, a hypernetwork (Ha et al., 2017), is trained to **output** those 49 weights when given `a` and the shift. **Predict** how the generated network compares with one trained from scratch for 30 steps, and for 300. Then `hypernetwork --outside`, with values of `a` never seen. What is being differentiated, with respect to what? Compare with M2.
- **M7. A step with no gradient.** A spiking neuron fires (1) or does not (0): a step function, whose derivative is zero wherever it exists. `surrogate --backward true` trains a spiking network with the true derivative; look at the gradient reaching the first layer, and explain the accuracy all the same. Then `surrogate --backward surrogate`: the forward pass is unchanged, and the backward pass uses the derivative of a smooth curve in place of the step's (a surrogate gradient; read `Spike`). Try `--slope 100` and `--slope 0.5`. The gradient used is not the true one. Why does training work? Networks that round their weights to a few values use the same trick, the straight-through estimator (Bengio et al., 2013): the backward pass treats the rounding as the identity. What do the two tricks need from the substitute derivative, and what can they do without?
- **M8. A server that chooses the weights.** In Part 3 a batch of 32 defeated the attacker, who only observed. In federated learning the server also sends the model, so a dishonest server can choose its weights (Fowl et al., 2022). `chosen_weights` sets the first layer so that every unit measures the mean brightness of the image and fires above its own threshold, then reads the batch off one gradient with the ratio of Part 3, with no optimisation. **Predict:** of the 32 images, how many does it read exactly? Then `chosen_weights --hidden 1024`. Why not all 32? Read `choose_first_layer` in `dllabs/grads/leakage.py`. Is a large batch a guarantee of privacy? The responsible-use rule at the top of the lab holds here too: a small model and the lab's own digits.
- **M9. A lower bound.** In Part 1 the attack found bad images. When it finds none, that proves nothing: the accuracy it leaves is an upper bound on the accuracy under every change within ε. A [certified](theory/gradients.md#certified-robustness-and-interval-bound-propagation) accuracy is a lower bound.
  - **By hand** first. (1) A score `w · x + b` with `w = (2, -1, 0.5)`, `b = 0.3` and `x = (1, 1, 1)`; each input may move by ε = 0.2. What is the lowest score, and which input gives it? Show that the score drops by ε times the L1 norm of `w` (the sum of the absolute values of its entries), the change that Lecture 9 notes, §4.2, derive for the fast gradient sign method; here it gives the lowest score.
  - (2) `h1 = relu(x1 + x2)`, `h2 = relu(x1 - x2)`, `out = h1 - h2`, with both inputs anywhere in [0.5, 1.5]. Push the box through one step at a time: an interval for each sum, then for each ReLU, then for `out`. Every input in the box gives `out` above 0.5; can your intervals prove it? Why not? This is interval bound propagation (IBP; Gowal et al., 2018).
  - **Predict:** at ε = 0.01 the ten-step attack leaves about 95% of the shipped classifier's answers right. What fraction can be certified? And at 0.05? Then `certify` (45 seconds). It pushes the box of allowed images through the network in the same way (read `dllabs/grads/bounds.py`), for the shipped classifier and for one trained with the bound in its loss (`train_ibp`, shipped, 5 minutes to retrain). At 0.05, is the shipped model fragile, or is the bound loose? What did training with the bound change? Then `certify --checkpoints ibp_classifier.pt --budgets 0.1 0.2`, and compare with the penalty of Part 4 at the same ε. (The coding challenge has you write these bounds yourself.)

## Names you will meet (no experiments)

- **Spiking neural networks** communicate by spikes in time, as neurons do, and can run on special low-power chips (Intel's Loihi, for instance; Davies et al., 2018). Surrogate gradients (M7; Neftci et al., 2019) are how they are trained today. They are a research and hardware topic rather than a competitor of ordinary networks in accuracy.
- **Hypernetworks** (M6; Ha et al., 2017) are networks whose output is the weights of another network.
