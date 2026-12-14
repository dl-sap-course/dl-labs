# Build it, and prove it works

Today you write a training script for a digit classifier, with whatever help you like: a colleague, a textbook, an AI assistant. An assistant writes a plausible training loop in seconds, so most of the work is in checking it. A wrong training script rarely crashes: it runs, the loss goes down, and it prints an accuracy that looks reasonable. In this lab you test a training script by what it does when it runs. You predict what a correct script must show, run a checker on your own script, plant known mistakes in a copy to see which checks catch them, and write a check of your own for a mistake that gets through.

![The lab in four steps: Part 1 predict the numbers of a correct script; Part 2 build your file, then run the checker; Part 3 plant mistakes and see which are caught; Part 4 write a check for one that is not](theory/figures/build-map.svg)

Background and the standard names of everything used here are in the [theory note](theory/build.md) (the *Theory* button on the page).

**If the session is 2 hours:** Part 1 (12 min), Part 2 (20), Part 3 (38), Part 4 (25), closing check (10). A Monday slot is about 105 minutes, so Part 3's page marked **Extra** (one row on five seeds) is skipped first. **Leave for later or for home:** that page, the three more mistakes after Part 4, the derivation, and the coding challenge. **In a 3-hour session** the three more mistakes and the derivation fit too; the coding challenge is for pairs who finish early, or for home.

## The task

### What you write

Write one Python file, for example `my_lab/digits.py` (make the folder `my_lab/` at the top of the project first; there is no starter file), that trains a network to recognise handwritten digits. It must define three functions:

```python
# returns a torch.nn.Module: images (n, 1, 28, 28) in, logits (n, 10) out
def make_model():
# returns one number (a tensor): how wrong the model is on this batch
def loss(model, images, labels):
# improves the model in place, using `steps` updates
def train(model, images, labels, steps, seed):
```

The logits are the ten outputs before the softmax, one per class. Everything else is your choice: the architecture, the optimiser, the batch size. The checker imports your file, so anything that should run only when you run the file yourself (training, printing, plotting) goes under `if __name__ == "__main__":`; without it, every check first waits for your whole training run.

![One update of training, which your train function repeats: draw a mini-batch, forward pass, loss, backward pass, optimiser step, zero the gradients](theory/figures/build-training-loop.svg)

The digits are the MNIST data set, from `dllabs.data.digits`: `digits.load("train")` gives the 60,000 training images as floats between 0 and 1, shape `(n, 1, 28, 28)`, with their labels 0 to 9, and `digits.load("test")` the 10,000 test images. You do not need to load anything yourself: the checker gives your functions the data. The figure above is the update your `train` repeats.

### What the checker does

![What the checker does with the three functions of your file, check by check: four checks use a new, untrained model (shapes on 5 images, the loss on 256 images, one backward pass, the loss on 32 and on 320 images), three run your train first (300 updates on 32 images, two runs with one seed and one with another, 600 updates on 2,000 images scored on 2,000 test digits)](theory/figures/build-checker.svg)

A checker runs your file and asks seven questions of it, the seven boxes above:

```bash
python -m dllabs.tools.check_training my_lab/digits.py
```

It does not read your code: it only calls your three functions, as the figure shows. It measures accuracy with the model in evaluation mode, whatever mode `train` left it in. For each check it prints `pass` or `FAIL` and what it observed; finding the cause of a `FAIL` is up to you.

## Part 1. Before you write anything (12 min)

### Two numbers from the lectures

<!-- block: by-hand id=start_numbers fields="loss at the start; examples right after memorising, of 32" -->
![Ten logits turned into probabilities by the softmax; the cross-entropy loss is minus the log of the probability of the correct class](theory/figures/build-softmax.svg)

Two of the checks compare a number with what the lectures give.

- **Loss at the start.** A model that knows nothing gives every class the same probability. Lecture 5.1, *Cross-entropy loss*, gives its [cross-entropy loss](theory/build.md#logits-softmax-and-cross-entropy) for `C` classes: `log C`. What number should the checker print for 10 classes? (PyTorch's logarithm is the natural one.)
- **Can memorise 32 examples.** Lecture 5.6, *Architecture choice and training protocol*, advises making a model [overfit a small subset](theory/build.md#overfitting-a-small-batch) first. Trained on 32 examples only, how many of those same 32 should a correct script get right?

### The other five

<!-- block: by-hand id=expect -->
![The seven checks of the checker and what each one feeds your functions](theory/figures/build-checker.svg)

For each of the other five checks, write down what a correct training script should show, with a number where you can. Lecture 2.4, *Proper evaluation protocols*, gave the reasons behind seeds and scoring on digits the model never saw.

1. **Shapes.** What comes out when 5 images go in?
2. **Gradient reaches every layer.** After one backward pass of a new, untrained model, may a whole layer (its weight matrix, or its bias) have a gradient of zero? May a single weight?
3. **Loss does not depend on the batch size.** The loss of the same untrained model on 32 examples and on 320 examples: how should they compare?
4. **Same seed, same result.** The seed is the number `train` is given to start its random choices. What should two runs with the same seed give? And a run with another seed?
5. **Learns digits.** What accuracy on new digits would convince you?

<!-- block: discuss id=own_checks -->
Which of the seven would you have thought to check on your own?

## Part 2. Build it (20 min)

<!-- block: implement id=own file=my_lab/digits.py -->
![One update of training: draw a mini-batch, forward pass, loss, backward pass, optimiser step, zero the gradients](theory/figures/build-training-loop.svg)

- **Write the file,** by any means. If you start from the loop in Lecture 1 notes, §1.2 (*Implementing a network: PyTorch*), note that `train` receives a number of updates, not epochs, and a seed; that loop takes its batches in order without shuffling, and the checker's "same seed, same result" fails such a script.
- **Explain the loop:** where do the five parts of an update happen in your file (the figure above; theory note, [The training loop](theory/build.md#the-training-loop))? Mark each with a comment, and explain it to whoever works with you.
- **Predict:** before the first run, which of the seven checks will your file fail, and why? If you expect none to fail, which one are you least sure of? <!-- predict: choice multi options="shapes; loss at the start; gradient reaches every layer; loss does not depend on the batch size; can memorise 32 examples; same seed, same result; learns digits; none" -->
- **Run:** `python -m dllabs.tools.check_training my_lab/digits.py`
- **For every `FAIL`,** read the symptom, form a guess about the cause, and test the guess before you change anything. A `FAIL` is not always your mistake: the checker assumes things about how a script is written, and a correct but unusual script can fail a check.
- **Keep a log:** every run appears on the page as an attempt. In its note write what failed, what you guessed, what it turned out to be, and whether it was your mistake or the checker's assumption. If an AI assistant wrote the code, note which failures were its mistakes and whether it found them when asked.
- **If all seven pass at once,** your log has nothing in it yet. Make a copy of your file, `my_lab/digits_sgd.py`, that is still correct but fails one check (plain SGD at learning rate 0.01 is one way), and write down which assumption of the checker it breaks.
- **Predict:** which checks will the copy fail? <!-- predict: choice multi options="shapes; loss at the start; gradient reaches every layer; loss does not depend on the batch size; can memorise 32 examples; same seed, same result; learns digits; none" -->
- **Run:** `python -m dllabs.tools.check_training my_lab/digits_sgd.py`

<!-- block: discuss id=proof -->
**Done** when all seven pass. Do seven passes prove that your code is correct?

## Part 3. Break it (38 min)

### Eight mistakes

<!-- block: grid id=mistakes multi choices="shapes; loss at the start; gradient reaches every layer; loss does not depend on the batch size; can memorise 32 examples; same seed, same result; learns digits; none" -->
![The seven checks of the checker and what each one feeds your functions](theory/figures/build-checker.svg)

Copy your working file to `my_lab/broken.py` and leave the working file alone. Make these mistakes in the copy **one at a time**, undoing each before the next (copy the working file over `my_lab/broken.py` again before each row), and run the checker after each.

**Reason it out**, for each row:

<!-- steps -->
1. Where does the mistake sit: in `make_model`, in `loss`, or in `train`? Look at the figure: which checks call that function, and which do not call it at all?
2. What does the mistake change: the shape of the output, the value of the loss, which weights get a gradient, the data an update sees, or nothing a number shows?
3. A check can catch a mistake only if the mistake changes what that check looks at. Which boxes of the figure look at the thing the mistake changes?

For each row, write which checks will catch it, if any, then make the change and run the checker from that row.

| Mistake | Which checks will catch it? | What happened |
|---|---|---|
| Never clear the gradients between updates | | |
| Apply a softmax before a loss that already applies one | | |
| Freeze the first layer (`requires_grad = False` on its weights and bias) where the model is made, in `make_model` | | |
| Draw the batches without using the seed | | |
| Sum the loss over the batch instead of averaging it. Summing is not wrong in itself (lecture 5.2 writes the SGD update with a sum), but it ties the effective learning rate to the batch size | | |
| Draw half of every batch from the test split, `digits.load("test")`, with its labels | | |
| Inside `loss`, write the label into the first ten pixels of each image before the model sees it | | |
| Apply a log-softmax before a loss that already applies one | | |

- **Run:** `python -m dllabs.tools.check_training my_lab/broken.py`, after each change.

<!-- block: discuss id=last_row after=mistakes -->
**The last row: is it a mistake?** If it passed every check, compare the loss it prints with the loss of your correct file, on the same batch.

### The first layer, frozen in another place

<!-- block: predict-run -->
![One update of training: draw a mini-batch, forward pass, loss, backward pass, optimiser step, zero the gradients](theory/figures/build-training-loop.svg)

Make a copy of your correct file, `my_lab/frozen_in_train.py`, and freeze the first layer inside `train` this time, after the model has been made, instead of in `make_model`.

**Reason it out:** in the figure of *Eight mistakes*, which checks call `train`, and which make a new model with `make_model` and never call `train`?

- **Predict:** which checks will still see it? Why? <!-- predict: choice multi options="shapes; loss at the start; gradient reaches every layer; loss does not depend on the batch size; can memorise 32 examples; same seed, same result; learns digits; none" -->
- **Run:** `python -m dllabs.tools.check_training my_lab/frozen_in_train.py`
- **Look at:** the gradient check. Which of the checks that failed in *Eight mistakes* for the layer frozen in `make_model` pass now, and which of them call `train`?

### Extra: one row on five seeds

<!-- block: predict-run -->
![The four checks that compare a number with a limit: the loss at the start passes between 1.80 and 2.80; the loss on 320 examples over the loss on 32 between half and twice; memorising passes only at 32 of 32; learning digits from 85%](theory/figures/build-limits.svg)

A verdict from one run is one draw. `--seed` changes the starting weights and the seed given to `train`; the images stay the same. Your runs so far were seed 0. The figure shows where the checker draws its limits.

Pick the mistake whose number on seed 0 came closest to its limit, and put it back in `my_lab/broken.py`. If none came close (with many scripts the frozen layer, the uncleared gradients and the doubled softmax give the same verdict on most seeds, so four more seeds rarely change it), use the mistake of the *Extra* section "make the learning rate a hundred times larger" instead, and run it once with seed 0 first: `python -m dllabs.tools.check_training my_lab/broken.py`.

**Reason it out**, one step at a time:

<!-- steps -->
1. On seed 0, how far was the number from its limit, in the units of the figure?
2. Another seed gives other starting weights and other batches. In the table you filled in, how much did the numbers of a check differ between mistakes that should affect it about equally? That is a rough size of the change from one draw to the next.
3. If the number can move by more than its distance to the limit, the verdict can flip.

- **Predict:** of the four other seeds, on how many will the verdict be the same as on seed 0? <!-- predict: number -->
- **Run:** `python -m dllabs.tools.check_training my_lab/broken.py --seed 1`, then `--seed 2`, `--seed 3` and `--seed 4`.
- **Look at:** does the verdict depend on the draw? How many runs would you want before you write "caught" or "not caught"?

### What the mistakes showed

<!-- block: discuss id=unexpected after=mistakes -->
![The seven checks of the checker and what each one feeds your functions](theory/figures/build-checker.svg)

**Which mistakes were caught by a check you did not expect?**

<!-- block: discuss id=least after=mistakes -->
**Which mistake cost least?** Did any pass all seven checks? Does the model still learn? Is it therefore not a mistake? Compare with a script that uses another optimiser.

## Part 4. Write the missing check (25 min)

### Your check

<!-- block: implement id=mycheck file=my_lab/my_check.py -->
**Design a check** that catches one of the mistakes that got through, or the one that cost least, and that your correct version passes. Write it in `my_lab/my_check.py`. It is given the file to check as `sys.argv[1]`: load it with `from dllabs.tools.check_training import load` and `lab = load(sys.argv[1])`, then use `lab.make_model`, `lab.loss` and `lab.train` as the checker does. Print one line that starts with `pass` or `FAIL` and says what you measured, for example `print(f"pass  loss after memorising: {value:.3f} (limit 0.1)")`; the words before the colon name the check on the page. Every run below is kept here as an attempt, with a line for your notes.

<!-- block: grid id=check_on each choices="passes; fails" -->
**Test your check on three files,** two of them correct: your working file, and a copy of it with one honest change. The change can be plain SGD in place of your optimiser (the copy `my_lab/digits_sgd.py` of Part 2, if you made it) or [label smoothing](theory/build.md#label-smoothing) in the loss, `F.cross_entropy(logits, labels, label_smoothing=0.1)`, which trains towards a target of 0.91 on the right class and 0.01 on each of the others. A check that rejects a correct script is wrong too: change it until it passes both correct files and still catches the mistake. Predict each row, then run it from its row.

| File | Will your check pass it or fail it? | What happened |
|---|---|---|
| Your working file, `my_lab/digits.py` | | |
| The mistake it should catch, made again in `my_lab/broken.py` | | |
| A correct copy with one honest change, `my_lab/digits_sgd.py` | | |

- **Run:** `python -m dllabs.tools.check_mine my_lab/my_check.py my_lab/digits.py`
- **Run:** `python -m dllabs.tools.check_mine my_lab/my_check.py my_lab/broken.py`
- **Run:** `python -m dllabs.tools.check_mine my_lab/my_check.py my_lab/digits_sgd.py`

### A mistake of your own

<!-- block: predict-run -->
**Invent a mistake of your own** that passes all seven checks and yours, in `my_lab/my_mistake.py`. The rule: a mistake must show a consequence. Name one number that it changes (a loss, an accuracy, a result on another seed) and show it. A change that alters nothing, like the last row of Part 3, does not count. If you work with others, swap files: can they find it?

- **Predict:** which of the seven checks will your mistake fail? <!-- predict: choice multi options="shapes; loss at the start; gradient reaches every layer; loss does not depend on the batch size; can memorise 32 examples; same seed, same result; learns digits; none" -->
- **Run:** `python -m dllabs.tools.check_training my_lab/my_mistake.py`
- **Look at:** which number shows your mistake? Write it down: it is what someone checking your file has to find. Then run your own check on it too.
- **Predict:** will your own check pass your mistake or fail it? <!-- predict: choice options="passes; fails" -->
- **Run:** `python -m dllabs.tools.check_mine my_lab/my_check.py my_lab/my_mistake.py`

<!-- block: discuss id=never after=runs -->
**Question:** what can tests of this kind never tell you?

<!-- block: discuss id=indaba after=never -->
**Last question, if three minutes are left.** [Early stopping](theory/build.md#early-stopping) evaluates the model on held-out data during training, keeps the parameters with the lowest held-out loss, and stops once that loss has not improved for `patience` evaluations in a row. A beginners' practical from the Deep Learning Indaba 2025 asks: "Implement `train_with_early_stopping` with `patience`. Save the **best** parameters (lowest test loss)." It then reports the test accuracy on the same split. The code runs, and every check in this lab would pass it. Which printed number does this make too optimistic, and why? How would you fix it with one more split?

## Extra: three more mistakes

<!-- block: grid id=more multi choices="shapes; loss at the start; gradient reaches every layer; loss does not depend on the batch size; can memorise 32 examples; same seed, same result; learns digits; none" -->
The same as Part 3, one at a time, in `my_lab/broken.py`. If you already ran the larger learning rate on five seeds in Part 3, run its row anyway (it is seed 0) and write in its note on how many of the five seeds it was caught.

| Mistake | Which checks will catch it? | What happened |
|---|---|---|
| Pair the labels with the wrong images inside the training loop | | |
| Make the learning rate a hundred times larger | | |
| Use the same batch for every update | | |

- **Run:** `python -m dllabs.tools.check_training my_lab/broken.py`, after each change.

<!-- block: discuss id=same_symptoms after=more -->
Two of these may give exactly the same symptoms. What does that say about reading a cause from a `FAIL`?

## One derivation: two numbers the checker relies on

Work this out on paper, after the lab if you run out of time.

<!-- block: derive id=derivation -->
![Ten logits turned into probabilities by the softmax; the cross-entropy loss is minus the log of the probability of the correct class](theory/figures/build-softmax.svg)

1. A classifier gives each of 10 classes the same probability. Compute its cross-entropy loss, minus the log of the probability of the right class.
2. By mistake, probabilities are fed to a loss that applies a softmax again. In the best case the model puts probability 1 on the right class and 0 on the nine others. Apply the softmax to those ten numbers and compute the loss. Can training push it lower?

## Closing check (10 min)

<!-- block: quiz id=closing -->
1. A freshly initialised classifier for 10 classes has a loss of 2.30. This tells you: (a) the model has learned; (b) the learning rate is too high; (c) it is guessing, as it should; (d) the model is broken. [Part 1]
2. A model cannot reach high accuracy even on the 32 examples it is trained on. The first suspect is: (a) a bug in the model, the loss or the training loop; (b) too little data; (c) overfitting; (d) the test set. [Part 3]
3. Your training loss is about 64 times larger when you use a batch of 64 instead of 1. Most likely: (a) the model is unstable; (b) the data is harder; (c) the gradients are never cleared; (d) the loss is summed over the batch, not averaged. [Part 3]
4. Two runs with the same seed give different results. This matters because: (a) it never matters; (b) the model is wrong; (c) you can no longer tell whether a change you made had an effect; (d) the GPU is broken. [Part 3]
5. All your checks pass. You may conclude that: (a) the code is correct; (b) the code has none of the faults these checks look for; (c) the model is the best possible; (d) no further testing is needed. [Part 2]

## Coding challenge: stop early, honestly (optional, about 60 min)

### Stop early, keep the best

<!-- block: implement id=my_stopping file=my_lab/my_stopping.py -->
![One update of training: draw a mini-batch, forward pass, loss, backward pass, optimiser step, zero the gradients](theory/figures/build-training-loop.svg)

The last question of Part 4 quoted a practical that stops training on the test split. Here you write [early stopping](theory/build.md#early-stopping) the right way, then measure what the other way changes. Write one function in `my_lab/my_stopping.py`:

```python
# trains a new model of your script with early stopping, and returns it
def fit(lab, images, labels, held_out, patience, seed):
```

`lab` is your training script of Part 2: call `lab.make_model()` once, then `lab.train(model, images, labels, 50, ...)` in rounds of 50 updates, with another seed each round so that the batches change. After every round, `held_out(model)` gives the loss on 1,000 training digits that `lab.train` never sees, the [validation set](theory/build.md#training-validation-and-test-splits). Keep the weights of the lowest loss so far, stop once `patience` evaluations in a row have not beaten it, and return the model with the kept weights. If the file is missing, the checker writes a starter that trains for 12 rounds and returns the last weights.

The checker asks three things: the returned model has the lowest held-out loss of all your evaluations; training stopped exactly `patience` evaluations after the best one (3 here); nothing loaded the test split while `fit` ran. Before you save the best weights, find out what `model.state_dict()` returns: copies of the weights, or the tensors the next update will change?

- **Predict:** which checks will the starter fail? <!-- predict: choice multi options="keeps the best weights; stops on time; never reads the test split; none" -->
- **Run:** `python -m dllabs.tools.check_stopping my_lab/my_stopping.py my_lab/digits.py`, on the starter, then until all three pass.
- **Look at:** the two accuracies at the end, on the 1,000 digits training stopped on and on 9,500 test digits that nothing used.

<!-- block: discuss id=my_stopping_why after=runs -->
**Question:** which mistakes did the checker find in your attempts? By how much did they change the accuracy on the 9,500 unused digits? Could a check that looks only at that accuracy have found them?

### Stop on the test digits

<!-- block: predict-run -->
`--stop-on test` makes `held_out` measure the loss on 500 test digits, as the practical of Part 4 does. `--runs 10` then runs `fit` on seeds 0 to 9 and keeps the run with the highest accuracy on those 500 digits, as a report that gives its best run does. The other 9,500 test digits are used by nothing: they show what each model really does on new digits.

**Reason it out**, one step at a time:

<!-- steps -->
1. Ten runs differ in their starting weights and batches. On 9,500 digits their accuracies differ a little; on 500 digits, each digit is 0.2 points, so they differ more.
2. The kept run is the one with the highest number on the 500 digits. Is it the best model, or the luckiest one on those 500?
3. Its accuracy on the 9,500 unused digits does not depend on which run was kept.

- **Predict:** in one run stopped on the 500 test digits, how will its accuracy on them compare with its accuracy on the 9,500 unused ones? <!-- predict: choice options="higher; about the same; lower" -->
- **Run:** `python -m dllabs.tools.check_stopping my_lab/my_stopping.py my_lab/digits.py --stop-on test`
- **Predict:** with ten runs, how will the kept run's accuracy on the 9,500 unused digits compare with the average of the ten runs there? <!-- predict: choice options="clearly higher; about the same; clearly lower" -->
- **Run:** `python -m dllabs.tools.check_stopping my_lab/my_stopping.py my_lab/digits.py --stop-on test --runs 10`
- **Look at:** the ten runs, seed by seed. Which of the two accuracies is higher for every run? The kept run reports its accuracy on the digits it stopped on: how far is it from its accuracy on unused digits?

<!-- block: discuss id=stop_report after=runs -->
**Questions:** every run scores higher on the 500 digits than on the 9,500, even before one is kept. Is that because each run stopped on them, or because of which 500 digits they are? `--seed 1` cuts the test split differently: what would it tell you? What should the practical have reported instead, and how?

## What to hand in

Your file, your check, and the file that "Save my work" writes: it holds your attempts of Part 2, the tables of Parts 3 and 4, your predictions and your answers.

## Reading

The checks and the mistakes of this lab are standard ones, with published sources. Your instructor hands out the list after the lab: several of the texts answer Part 4.
