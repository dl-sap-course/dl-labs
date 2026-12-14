# Build it, and prove it works: theory

This note collects the background for the lab: what a training loop does, the loss of a classifier, how the batch, the seed and the data splits enter, and two common additions to training (label smoothing and early stopping). Most of it recalls the lectures on fundamentals, backpropagation and optimisation, with the names PyTorch uses.

## In the lectures

- Lecture 1.2, part 3, *Implementing a deep network: PyTorch* (Lecture 1 notes, §1.2 *Current applications and success*): a complete MNIST training script, with a model, a criterion, an optimiser, input normalisation and a loop over mini-batches. Its batches come in order, without shuffling.
- Lecture 2.1, *Loss and risk* (part 2, *Risk, empirical risk*): the loss of a data set as the average of the losses of its examples (the empirical risk).
- Lecture 2.2, *Over and under fitting*: why a perfect training score can mislead.
- Lecture 2.4, *Proper evaluation protocols*, and Lecture 2 notes, §4.1 *Meta-parameters and their variability* and §4.3 *Ways to fool yourself*: training, validation and test sets, never tuning on the test set, how much one network's test error moves when only the random initialisation changes, and reporting only the lucky seed as a way to fool yourself.
- Lecture 3 notes, §5 *Gradient descent* and §6 *Back-propagation*: the update rule, and how the gradient of every weight is computed.
- Lecture 4.2, *Autograd* (Lecture 4 notes, §2.2 *Basic mechanics*): `requires_grad`, and the slide *Gradients accumulate*: `backward()` adds to the `grad` field of every parameter, so it must be reset before the next backward pass, or kept on purpose to sum the gradients of several mini-batches.
- Lecture 5.1, *Cross-entropy loss* (Lecture 5 notes, §1.2 *Soft-max and cross-entropy*): logits, softmax and cross-entropy, `nn.LogSoftmax` with `nn.NLLLoss` against `nn.CrossEntropyLoss`, the log-sum-exp trick, and the loss to expect from an untrained classifier.
- Lecture 5.2, *Stochastic gradient descent* (Lecture 5 notes, §2.1 *From gradient descent to mini-batches*): mini-batches, epochs, re-shuffling at every epoch, and the training loop in PyTorch. Its part *Momentum and moment estimation* (Lecture 5 notes, §2.4 *Adam*) gives Adam.
- Lecture 5.3, *PyTorch optimizers*: `torch.optim`, `zero_grad()` and `step()`.
- Lecture 5.5, *Parameter initialization*: why the starting weights are random, and at which scale. Its part *Data normalization*: the statistics of the inputs are computed on the training set only and applied to the test set.
- Lecture 5.6, *Architecture choice and training protocol* (Lecture 5 notes, §6): make the model overfit a small subset of the data before training it on the full set; the effect of a learning rate that is too small or too large; and a test loss that rises while the test accuracy stays put.
- Lecture 6.3, *Dropout* (Lecture 6 notes, §3.4 *Dropout in PyTorch*), and Lecture 6.4, *Batch normalization*: layers that behave differently in training and in evaluation, `model.train()` and `model.eval()`, and forgetting to switch as a classic bug.
- Lecture 8.5, *DataLoader and neurosurgery* (Lecture 8 notes, §5.1 *Feeding data with a DataLoader* and §5.3 *Fine-tuning*): a `DataLoader` that shuffles the training set at every epoch, and freezing parameters with `requires_grad = False`.
- Lecture 14 notes, §3.1 *The objective*: the check of the loss at the start, repeated on a language model with $V$ classes, one per token.

What this lab adds: no lecture is about checking training code. The lectures give some of the facts above as advice (the loss to expect at the start, overfitting a small subset first, resetting the gradients); the lab turns them into checks that a running script must pass, and asks which mistakes those checks cannot see. Label smoothing and early stopping are not in the lectures; their sections below are self-contained. The "early evaluation stopping" of lecture 2.4 is something else: stopping an investigation as soon as the results look good.

| In the lectures | In this lab |
|---|---|
| parameters $w$ (lecture 5 notes), or $w, b$ layer by layer (lecture 3) | $\theta$, all the parameters together |
| $\eta$, the learning rate, also called the `step size` (lectures 3.5 and 5.2) | $\eta$, the learning rate (`lr`) only |
| $t$, the index of the iteration (lecture 5.2) | an update, counted by `step` in the code; this note writes no index, and $k$ here is a class |
| $C$ classes (lectures 2 and 5); $V$, the size of the vocabulary (lecture 14) | $K$ classes |
| logits $f$, one-hot target $z$ and estimated posterior $\hat p$ (lecture 5.1, lecture 5 notes §1.2) | logits $z$, the correct class $y$, and probabilities $p_k$ |
| the mini-batch gradient **summed** over the $B$ samples (lecture 5.2, *Vanilla mini-batch SGD*; lecture 5 notes §2.1) | the loss and its gradient **averaged** over the batch, as `F.cross_entropy` does by default and as the lecture's own code does; see [Mean or sum over the batch](#mean-or-sum-over-the-batch) |

## The training loop

Training adjusts the parameters $\theta$ of a model $f_\theta$ so that a loss $L(\theta)$, measured on training examples, becomes small. Gradient descent does it in small steps. One update on a mini-batch (a few examples drawn from the training set) has five parts:

1. **Forward pass.** Compute the model's outputs on the batch, $f_\theta(x_1), \dots, f_\theta(x_B)$, where $B$ is the batch size.
2. **Loss.** Compare the outputs with the labels and reduce them to one number $L(\theta)$.
3. **Backward pass.** Compute the gradient $\nabla_\theta L$ by backpropagation (`loss.backward()`). PyTorch stores the gradient of each parameter tensor `p` in `p.grad`.
4. **Step.** Change the parameters in the direction that lowers the loss. For plain stochastic gradient descent (SGD) with learning rate $\eta$:
$$\theta \leftarrow \theta - \eta \, \nabla_\theta L(\theta).$$
Other optimisers, such as Adam, compute the step differently from the same gradient (`optimiser.step()`).
5. **Zero the gradients.** `loss.backward()` adds the new gradient to whatever is already in `p.grad`; it does not overwrite it. The stored gradients must therefore be set to zero before the next backward pass (`optimiser.zero_grad()`), unless adding them up is intended (gradient accumulation, used to simulate a larger batch). Lecture 4.2, *Autograd*, shows this on the slide *Gradients accumulate*, and lecture 5.2 uses it on purpose to sum the gradient over the mini-batches of an epoch.

![The five parts of one update drawn as a cycle: forward pass, loss, backward pass, step, zero the gradients, then a new mini-batch.](figures/build-training-loop.svg)

*Follow the arrows once round: each turn is one update, and only the step changes the parameters.*

A pass through the whole training set is an epoch. Lecture 5.3, *PyTorch optimizers*, writes the same loop with `torch.optim`. A typical loop in PyTorch:

```python
optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
for step in range(steps):
    idx = torch.randint(0, len(images), (64,), generator=g)   # draw a mini-batch
    optimiser.zero_grad()
    value = loss(model, images[idx], labels[idx])             # forward pass and loss
    value.backward()                                          # backward pass
    optimiser.step()                                          # update
```

Two flags change what a module does. A parameter with `requires_grad = False` gets no gradient (`p.grad` stays `None`) and is not changed by the optimiser: the parameter is frozen. And `model.train()` and `model.eval()` switch layers such as dropout and batch normalisation between their training and their evaluation behaviour; for a model without such layers they change nothing. Lecture 6.3, *Dropout*, introduces the two modes, and lecture 8.5, *DataLoader and neurosurgery*, freezes parameters to fine-tune a trained network.

## Logits, softmax and cross-entropy

A classifier for $K$ classes outputs $K$ real numbers $z_1, \dots, z_K$ per example, the **logits**. They can be any real numbers. The **softmax** turns them into probabilities:
$$p_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}, \qquad k = 1, \dots, K.$$
Every $p_k$ is positive and they sum to 1.

The **cross-entropy loss** of one example with correct class $y$ is minus the log of the probability the model gives to that class:
$$\ell = -\log p_y = -z_y + \log \sum_{j=1}^{K} e^{z_j}.$$
It is 0 when $p_y = 1$ and grows without bound as $p_y \to 0$. It is the negative log-likelihood of the label under the model, so minimising it is maximum-likelihood training.

![Bar charts of five logits, some negative, and of their softmax probabilities, with the correct class and its loss marked.](figures/build-softmax.svg)

*The logits can be negative; the probabilities are positive, keep the order of the logits and sum to 1.*

**Computing it stably.** For large logits, $e^{z_j}$ overflows; for very negative ones, $p_y$ underflows to 0 and $\log 0 = -\infty$. The second form of $\ell$ avoids both with the log-sum-exp trick: with $m = \max_j z_j$,
$$\log \sum_j e^{z_j} = m + \log \sum_j e^{z_j - m},$$
where every exponent is now at most 0. The **log-softmax**, $\log p_k = z_k - \log \sum_j e^{z_j}$, is computed the same way. Lecture 5 notes, §1.2 *Soft-max and cross-entropy*, give the same trick.

**In PyTorch.** `F.cross_entropy(logits, labels)` (or `nn.CrossEntropyLoss`) takes the logits and applies the log-softmax inside. `F.nll_loss(log_probs, labels)` (negative log-likelihood) takes log-probabilities and only picks out $-\log p_y$; `F.cross_entropy` is `F.log_softmax` followed by `F.nll_loss`. Which of the two is used decides what the model's last layer must output: logits for `F.cross_entropy`, log-probabilities for `F.nll_loss`. Lecture 5.1 shows both pairs, `nn.LogSoftmax` with `nn.NLLLoss` and `nn.CrossEntropyLoss` alone, on the same logits.

## Chance level

A model that has learned nothing about the inputs can at best give every class its frequency in the data; when the classes are balanced, as in MNIST, that is the same probability for every class, $p_k = 1/K$. Its cross-entropy is then the same for every example, and that value is the chance-level loss. Accuracy has a chance level too: $1/K$ when the classes are balanced. The natural logarithm is used throughout, as in PyTorch. Lecture 5.1, *Cross-entropy loss*, gives the chance-level loss as a check at initialisation, and lecture 14 notes, §3.1 *The objective*, apply the same check to a language model, whose classes are the tokens of its vocabulary.

## Mean or sum over the batch

The losses $\ell_1, \dots, \ell_B$ of the examples in a batch are reduced to one number, usually by the mean:
$$L_{\text{mean}} = \frac{1}{B} \sum_{i=1}^{B} \ell_i, \qquad L_{\text{sum}} = \sum_{i=1}^{B} \ell_i.$$
`F.cross_entropy` uses the mean by default (`reduction="mean"`); `reduction="sum"` gives the sum.

The two differ by the factor $B$, and so do their gradients: one step of SGD on $L_{\text{sum}}$ at learning rate $\eta$ is the step on $L_{\text{mean}}$ at learning rate $B\eta$. Summing is a convention, not an error in itself: lecture 5 notes, §2.1, write the loss of the training set as an average and the mini-batch update with a sum. What it changes is that the learning rate is tied to the batch size: a learning rate chosen for one batch size no longer fits another.

## Overfitting a small batch

Overfitting is fitting the training examples, noise included, so closely that the error on new data is much higher than on the training data. On a large data set it is a problem. On a tiny one it is used as a test: train the model on a handful of examples only (a single batch, say 32) for a few hundred updates, and see how well it fits them. The model, the loss and the update all take part, so the check exercises them together. It runs in seconds, and it is one of the first checks in the published recipes for debugging training code. Lecture 5.6, *Architecture choice and training protocol*, gives the same advice for choosing an architecture: increase the capacity until the model overfits a small subset, then make sure it neither overfits nor underfits the full set. It says nothing about generalisation: a model that fits 32 examples may still do badly on new ones.

## Seeds and determinism

Training makes random choices: the initial weights, the order of the examples, the batches drawn, dropout masks. A computer produces these from a pseudo-random number generator, a deterministic sequence that starts from a number called the **seed**. The same seed gives the same sequence, and so, on the same hardware and software, the same training run.

In PyTorch, `torch.manual_seed(s)` sets the global generator. A separate generator, `g = torch.Generator().manual_seed(s)`, passed to functions such as `torch.randint(..., generator=g)` or `torch.randperm(n, generator=g)`, gives a stream of random numbers that does not depend on what other code has drawn before. A `DataLoader` with `shuffle=True` (lecture 8.5) draws a new order of the examples at every epoch, from the global generator unless it is given its own (`generator=g`).

Lecture 2.4, *Proper evaluation protocols*, shows why the seed matters for evaluation: the same MNIST script, run 100 times with only the random initialisation changed, gives a best run almost 20% better than the median, by luck alone, and reporting only the lucky seed is on its list of ways to fool yourself.

Some operations on a GPU are not deterministic even with a fixed seed, because the order of floating-point additions varies between runs; PyTorch's documentation on reproducibility lists them and the settings that avoid them.

## Training, validation and test splits

The labelled data are split into three disjoint parts:

- the **training set**, on which the parameters are fitted;
- the **validation set**, used to make choices such as the architecture or the learning rate;
- the **test set**, used once, at the end, to estimate how well the final model does on new data.

Lecture 2.4 draws the cycle: tune on the validation set, test once at the end. **Data leakage** is any path by which information about the test data, or about the labels to be predicted, reaches the model or the choices made during training. Lecture 5.5, *Data normalization*, avoids one such path: the mean and standard deviation used to normalise the inputs are computed on the training set only, then applied to the test set. The dataset of this lab, MNIST (60,000 training and 10,000 test images of handwritten digits), comes with a fixed training and test split; a validation set is taken out of the training images.

## Label smoothing

Label smoothing replaces the one-hot target (probability 1 on the correct class, 0 elsewhere) by a softened one. With smoothing $\varepsilon$ and $K$ classes the target is
$$q_k = (1 - \varepsilon)\,[k = y] + \frac{\varepsilon}{K},$$
where $[k = y]$ is 1 for the correct class and 0 otherwise, and the loss is the cross-entropy against this target:
$$\ell = -\sum_{k=1}^{K} q_k \log p_k.$$
With $\varepsilon = 0.1$ and $K = 10$, the target is 0.91 on the correct class and 0.01 on each of the others. PyTorch implements it as `F.cross_entropy(logits, labels, label_smoothing=0.1)`. It discourages the network from making its logits arbitrarily large and often improves accuracy and calibration slightly (Szegedy et al., 2016; Müller et al., 2019). It is a regulariser: it changes what training aims for, on purpose.

## Early stopping

Early stopping ends training before the training loss stops falling. The model is evaluated on held-out data at regular intervals; the parameters with the lowest held-out loss seen so far are saved, and training stops once that loss has not improved for a given number of evaluations in a row, the **patience**. The saved parameters are the result. It is a regulariser too, since it limits how far the parameters move from their initialisation (Goodfellow et al., 2016, section 7.8). Held-out loss and held-out accuracy need not agree: lecture 5.6 shows a test loss that rises while the test accuracy stays put, because the model grows more confident on the examples it gets wrong.

## Tests that observe behaviour

The checker of this lab runs code and measures what it does, without reading it. Planting known faults in a working program and counting which tests catch them is called mutation testing; it is a standard way to judge a set of tests. A test is judged on correct code as well: it should pass correct programs, including ones written differently from what its author had in mind.

## Names you will meet

| Name | Meaning |
|---|---|
| logits | the outputs of a classifier before the softmax, one real number per class |
| log-softmax | $\log p_k = z_k - \log\sum_j e^{z_j}$, computed stably; `F.log_softmax` |
| negative log-likelihood (NLL) loss | $-\log p_y$ from given log-probabilities; `F.nll_loss` |
| SGD | stochastic gradient descent: $\theta \leftarrow \theta - \eta \nabla L$ on a mini-batch |
| Adam | an optimiser that scales each parameter's step by running averages of its gradient and squared gradient (Kingma and Ba, 2015) |
| gradient accumulation | adding the gradients of several batches before one step, to simulate a larger batch |
| frozen parameter | a parameter with `requires_grad = False`: it gets no gradient and is not updated |
| dropout | a layer that sets random units to zero during training only (Srivastava et al., 2014) |
| evaluation mode | `model.eval()`: dropout off, batch normalisation uses its stored statistics |
| sanity check | a quick test of a property any correct training code must have |
| data leakage | information about the test data or the labels reaching training |
| mutation testing | judging a set of tests by how many planted faults they catch |

## Further reading

- Goodfellow, Bengio and Courville, 2016. *Deep Learning*. MIT Press. Chapter 6 (cross-entropy and softmax outputs) and section 7.8 (early stopping).
- Prince, 2023. *Understanding Deep Learning*. MIT Press. Chapter 5 (loss functions) and chapter 8 (measuring performance).
- Szegedy, Vanhoucke, Ioffe, Shlens and Wojna, 2016. "Rethinking the Inception Architecture for Computer Vision". CVPR. (Introduces label smoothing.)
- Müller, Kornblith and Hinton, 2019. "When Does Label Smoothing Help?". NeurIPS.
- Prechelt, 1998. "Early Stopping - But When?". In *Neural Networks: Tricks of the Trade*, Springer.
- PyTorch documentation, "Reproducibility" (notes on randomness and deterministic algorithms).
- Prenkaj, *Deep Learning — Lecture 5: Initialization and Optimization*, lecture notes of this course, adapted from F. Fleuret's Deep Learning Course (fleuret.org/dlc). Sections 1 to 3 and 6 cover the loss, the optimisers and the training protocol of this lab.
