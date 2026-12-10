# Gradients beyond training: theory

This note collects the background for the lab: what automatic differentiation computes, gradients with respect to the input and the attacks built on them, activation maximisation, what a weight gradient reveals about the data (gradient inversion in federated learning), how picture quality is measured (PSNR), gradients of gradients and the regulariser built on them, saliency maps, and certified robustness. It recalls the lectures on backpropagation and automatic differentiation. Symbols follow the handout: input $x$, label $y$, logits $z$, predicted probabilities $p$, loss $L$ (or $\ell$ for one example), weights $W$ or $\theta$, perturbation budget $\varepsilon$.

## In the lectures

- Lecture 3.6, *Back-propagation*, slide *The backward pass costs about twice the forward*, with Lecture 3 notes, §6.5 *Cost*: the cost of one backward pass, whatever the number of weights.
- Lecture 3 notes, §5.3 *Example: logistic regression*: the gradient of the logistic loss with respect to the weights, for the model of the warm-up (with labels $\pm 1$).
- Lecture 4.2, *Autograd* and *The autograd machinery*: the graph that PyTorch records, `requires_grad`, `torch.autograd.grad`, and the slide *Higher-order derivatives* (`create_graph=True`), which Part 4 and module M1 rely on. Lecture 4 notes, §2.4 *Controlling the graph*, differentiate the squared norm of a gradient, and Exercise 5 computes a Hessian-vector product with two calls to `torch.autograd.grad` (module M1).
- Lecture 4 notes, §3.3 *Linear layers on a batch*: the gradients of a linear layer, the weight gradient as outer products of the output gradient and the input; Parts 3 and 5 use them.
- Lecture 5.7, *Writing an autograd function*, with Lecture 5 notes, §7 *Writing an autograd function*: a custom forward and backward, checked with `gradcheck`. Exercise 10 of the notes writes a backward pass that is not the true derivative (a straight-through clamp), as module M7 does.
- Lecture 5 notes, Exercise 1: the gradient of the cross-entropy with respect to the logits.
- Lecture 7.5, *Autoencoders today*, slide *Training through the argmin*, with Lecture 7 notes, §5.2 *VQ-VAE: a discrete latent space*: the straight-through estimator of module M7.
- Lecture 9.3, *Visualizing the processing in the input*, with Lecture 9 notes, §3.2 *Gradient saliency* to §3.7 *Five answers to the same question*: saliency maps as input gradients, gradient × input, SmoothGrad, guided backpropagation, Grad-CAM, integrated gradients, and the slide *Sanity check: randomize the weights*, the test that module M3 measures.
- Lecture 9.4, *Optimizing inputs*, with Lecture 9 notes, §4.1 *Maximum response samples*: gradient ascent on the input with an image prior, the method of Part 2, shown on an MNIST convnet.
- Lecture 9.4, *Adversarial examples*, with Lecture 9 notes, §4.2 *Adversarial examples*: gradient ascent on the loss (*Maximizing the loss*), sign steps on MNIST (*On MNIST: larger, visible changes*), the slide *The fast gradient sign method* with a curve of accuracy against ε for a convnet on 2,000 test digits, which Part 1 checks on another classifier, PGD and adversarial training (*Stronger attacks, and attacks that transfer*).
- Lecture 10.3, *Non-volume preserving networks*, slide *Training the piecewise linear mapping*, with Lecture 10 notes, §4.3 *A one-dimensional example*: a loss that contains the derivative of the network with respect to its input, trained with `create_graph=True`, the mechanism of Part 4 used for another purpose.
- Lecture 11.2, *Spectral normalization*, with Lecture 11 notes, §3.5 *Spectral normalization*: a bound on how much a network's output can change, built layer by layer, as the bound of module M9 is; and power iteration, the method behind module M1.
- Lecture 7 notes, §3.4 *Noise2Noise* and §3.5 *Super-resolution*: image quality reported as PSNR in dB, defined below.

What this lab adds: what a weight gradient reveals about private data (Part 3), a gradient inside the loss used as a regulariser against attacks (Part 4), per-example gradients used as data (Part 5), and certified bounds (module M9). Lecture 10.3 differentiates through a derivative, but for a flow's change of density; gradient inversion, input-gradient regularisation, gradient scores of training examples and certificates are not in the lectures.

| In the lectures | In this lab |
|---|---|
| Loss $\mathscr{L}$ (slides); $\ell$ (Lecture 9 notes) | $L$, or $\ell$ for one example |
| Attacked input $\check x = x + \epsilon \operatorname{sign}(\nabla_x \mathscr{L}(f(x; w), y))$ (slide), $x_{\text{adv}}$ (Lecture 9 notes), not clipped | $x' = x + \delta$, clipped to $[0, 1]$ |
| $\eta = \epsilon \operatorname{sign}(w)$, the change of the input in Lecture 9 notes' linear argument | $\delta$; $\eta$ is only a learning rate |
| PGD iterate $x_k$ (slide) or $x_t$ (notes), projected onto the ball around the clean input ($x_0$ on the slide), with no clipping to $[0, 1]$ | $x^{(t)}$; $\Pi$ also clips to $[0, 1]$, and the lab starts from $x$ |
| Saliency of the "class score" before the softmax, $f_c$ (slides) or $S_c$, with map $M_c(x)$ (Lecture 9 notes) | saliency of the logit $z_c$; our map is $S$ |
| "Optimizing inputs", "maximum response samples", $x^\star = \arg\max_x f(x) - h(x)$ with an edge-energy prior $h$ (Lecture 9 notes, §4.1) | activation maximisation, regulariser $R$ (total variation) with weight $\lambda$ (`--smoothness`) |
| "Sanity check: randomize the weights", judged by eye | the model randomisation test, judged by rank correlation (M3) |
| Gradient of the cross-entropy $\hat p - z$, with $z$ the one-hot target (Lecture 5 notes, Exercise 1) | $p - \operatorname{onehot}(y)$; our $z$ is the logits |
| Pre-activations $s$ and their gradient $g = \partial L / \partial s$ (Lecture 4 notes, §3.3) | logits or outputs $z$ and $\delta = \nabla_z \ell$ |
| Logistic regression with labels $y \in \{-1, 1\}$, loss $-\log \sigma(y (w \cdot x + b))$ (Lecture 3 notes, §5.3) | labels $y \in \{0, 1\}$, loss $-\log p$ or $-\log(1 - p)$ |
| $\sigma(W)$, the largest singular value (Lecture 11 notes) | $\sigma$ is the sigmoid |

## Automatic differentiation in reverse mode

A program that computes a scalar $L$ from some tensors builds a **computational graph**: each operation is a node, and its inputs are the tensors it was applied to. **Reverse-mode automatic differentiation** (backpropagation is the special case used for training) walks this graph backwards from $L$ and applies the chain rule at each node. One backward pass gives the gradient of $L$ with respect to every tensor the computation started from that is marked as needing one, the **leaves** with `requires_grad=True`. Its cost is a small multiple of the cost of computing $L$, whatever the number of leaves (Baydin et al., 2018); for an MLP, about twice the forward pass (Lecture 3 notes, §6.5).

Nothing in this requires the leaves to be the weights or $L$ to be the training loss. Any scalar can be differentiated with respect to any leaf it depends on:

- the loss with respect to the weights: training;
- the loss, or one logit, with respect to the **input** $x$: attacks, saliency maps, activation maximisation (Parts 1 and 2);
- a mismatch between gradients with respect to a guessed input: gradient inversion (Part 3);
- a loss that itself contains a gradient, with respect to the weights: a gradient penalty (Part 4).

![The computational graph of L = (w x + b) squared, with the forward values above the nodes and the gradients of the backward pass below them, for the leaves w, x and b.](figures/gradients-autodiff.svg)

*One backward pass fills in a gradient for every leaf: the input $x$ gets one exactly like the weight $w$.*

In PyTorch, `loss.backward()` adds the gradients of `loss` into the `.grad` field of every leaf, while `torch.autograd.grad(loss, [t1, t2])` returns the gradients with respect to the listed tensors and stores nothing. To differentiate with respect to an input, mark it first: `x = x.clone().requires_grad_(True)`.

## Gradients with respect to the input

For a classifier $f$ with loss $L(f(x), y)$, the **input gradient** $\nabla_x L$ has the shape of the image: one number per pixel, saying how fast the loss changes when that pixel changes, to first order:
$$L(x + \delta) \approx L(x) + \nabla_x L^\top \delta \qquad \text{for small } \delta.$$
For logistic regression, $p = \sigma(w^\top x)$ with the sigmoid $\sigma(t) = 1/(1 + e^{-t})$ and the loss $-\log p$ for label 1 or $-\log(1 - p)$ for label 0, the input gradient is $(p - y) \, w$; the handout's derivation shows it. Lecture 3 notes, §5.3, derive the gradient of the same loss with respect to the weights, with labels $\pm 1$ (see the table above). The code is in `src/dllabs/grads/input_grad.py`.

## Adversarial examples and threat models

An **adversarial example** is an input $x' = x + \delta$, with $\delta$ small, that the model gets wrong although it gets $x$ right (Szegedy et al., 2014). Lecture 9.4 finds them by gradient ascent on the loss, starting from the image itself; on MNIST it uses steps along the sign of the gradient, because the gradient of a saturated softmax is tiny. "Small" has to be defined: a **threat model** fixes the set of changes the attacker may make. The usual choice is a ball in an **Lp norm** around $x$, of radius $\varepsilon$, the **perturbation budget**:

- $L_\infty$: $\lVert \delta \rVert_\infty = \max_i |\delta_i| \le \varepsilon$. Every pixel may change by at most $\varepsilon$. This is the threat model of the lab, with pixels in $[0, 1]$, so $\varepsilon = 0.1$ allows a tenth of the pixel range.
- $L_2$: $\lVert \delta \rVert_2 \le \varepsilon$. The total change is bounded, so a few pixels may change a lot.

The image must also stay valid: $x + \delta \in [0, 1]^n$. The **robust accuracy** at budget $\varepsilon$ is the fraction of test examples that are classified correctly under every change allowed by the threat model (see also [certified robustness](#certified-robustness-and-interval-bound-propagation)).

## FGSM and PGD

The attacker wants the change within the budget that raises the loss the most. To first order, the gain is $\nabla_x L^\top \delta$, and under $\lVert \delta \rVert_\infty \le \varepsilon$ it is largest for $\delta = \varepsilon \, \operatorname{sign}(\nabla_x L)$: every pixel moves by the full $\varepsilon$, up or down according to the sign of its gradient entry.

![Around an input with two pixels, the square of the L-infinity ball and the disc of the L2 ball, the input gradient, lines of equal first-order loss, and the points of each ball that raise the loss most.](figures/gradients-threat-model.svg)

*The grey lines are equal loss to first order: in the square the highest one is reached at a corner, the FGSM point; in the disc, along the gradient itself.*

Goodfellow et al. (2015) use the same argument to explain why adversarial examples exist: for a linear score $w^\top x$, the change $\varepsilon \operatorname{sign}(w)$ moves the score by $\varepsilon \lVert w \rVert_1$, which grows with the number of inputs (Lecture 9 notes, §4.2). The **fast gradient sign method** (FGSM; Goodfellow et al., 2015) takes this one step:
$$x' = \operatorname{clip}_{[0,1]}\big(x + \varepsilon \, \operatorname{sign}(\nabla_x L(x, y))\big).$$

**Projected gradient descent** (PGD; Madry et al., 2018) takes several smaller signed steps of size $\alpha$, and after each one projects back onto the allowed set:
$$x^{(t+1)} = \Pi\Big(x^{(t)} + \alpha \, \operatorname{sign}\big(\nabla_x L(x^{(t)}, y)\big)\Big),$$
where $\Pi$ clips every pixel to $[x_i - \varepsilon, \, x_i + \varepsilon] \cap [0, 1]$; for an $L_\infty$ ball, the projection is this clipping. The name comes from minimising the negative loss by gradient steps followed by a projection. Madry et al. start from a random point in the ball; starting from $x$ itself, as the lab does, is the basic iterative method of Kurakin et al. (2017). The lab uses $\alpha = \varepsilon / 4$ (`multi_step_attack` in `src/dllabs/grads/input_grad.py`). PGD is also used to train robust models: **adversarial training** minimises the loss on PGD examples instead of clean ones (Madry et al., 2018).

## Activation maximisation

**Activation maximisation**, also called **feature visualisation**, asks which input makes a chosen output of a network large (Erhan et al., 2009; Simonyan et al., 2014; Olah et al., 2017). Lecture 9.4 calls the results *maximum response samples*. Starting from a random image, it changes the image, not the weights, by gradient ascent:
$$x^\star = \arg\max_x \; \log p_c(x) - \lambda \, R(x),$$
where $p_c(x)$ is the probability of the target class $c$ (or, in other versions, its logit or the activation of one unit) and $R$ is a regulariser, an image prior that favours natural-looking images. The lab's `--smoothness` $\lambda$ uses a **total variation** penalty, the mean absolute difference between neighbouring pixels:
$$R(x) = \operatorname{mean}_{i,j} |x_{i+1,j} - x_{i,j}| + \operatorname{mean}_{i,j} |x_{i,j+1} - x_{i,j}|.$$
Lecture 9 notes, §4.1, use instead a penalty on the energy of edges at several scales. On large image networks two more priors are common: random shifts of the image at every step (jitter), which favour structure that does not depend on exact position, and optimising in a transformed space. Module M5 uses smoothness and jitter. The code is `maximise_class` in `src/dllabs/grads/input_grad.py`.

## Gradient of the cross-entropy with respect to the logits

For a classifier with logits $z_1, \dots, z_K$, softmax probabilities $p_k = e^{z_k} / \sum_j e^{z_j}$ and cross-entropy loss $\ell = -\log p_y = -z_y + \log \sum_j e^{z_j}$, differentiating gives
$$\frac{\partial \ell}{\partial z_k} = p_k - \mathbf{1}[k = y], \qquad \text{that is} \qquad \nabla_z \ell = p - \operatorname{onehot}(y).$$
Here $\mathbf{1}[k = y]$ is 1 for the correct class and 0 otherwise. If the last layer is linear, $z = W h + b$ with features $h$, the chain rule gives its gradients:
$$\nabla_W \ell = (p - \operatorname{onehot}(y)) \, h^\top, \qquad \nabla_b \ell = p - \operatorname{onehot}(y).$$
The same pattern holds for any linear layer $z = W x + b$: with $\delta = \nabla_z \ell$, the weight gradient is the outer product $\delta x^\top$ and the bias gradient is $\delta$. Lecture 5 notes, Exercise 1, derive the gradient with respect to the logits, and Lecture 4 notes, §3.3, the gradients of a linear layer, in other letters (see the table above). The lab uses this pattern twice: in Part 3, for the first layer, and in Part 5, where the size of the last layer's weight gradient of one example is used as a score for that example.

## Gradient inversion in federated learning

In **federated learning** (McMahan et al., 2017) the training data stay with many clients (phones, hospitals). In each round the server sends the current model; each client computes an update on its own data, typically the gradient of its mean loss over a batch, or the weights after a few local steps; the server averages the updates and changes the model. The data never leave the clients, which is the privacy argument for the set-up.

**Gradient inversion** (or gradient leakage) asks how much of a client's data can be recovered from the gradient it shares. Two kinds of method exist:

- **Analytic recovery** reads data directly off the gradients, using the structure of a layer, as in the by-hand question of Part 3 and module M8.
- **Optimisation-based recovery**, introduced as "Deep Leakage from Gradients" (DLG; Zhu et al., 2019), starts from random images $\hat x$ (and, if the labels are unknown, random soft labels $\hat y$) and adjusts them until the gradient they produce matches the shared gradient $g$:
$$\min_{\hat x, \, \hat y} \; \sum_{\text{layers}} \big\lVert \nabla_\theta L(\hat x, \hat y; \theta) - g \big\rVert^2 .$$
The objective contains a gradient, so minimising it requires differentiating through a gradient, a second-order computation (see the next sections). Later work matches the gradients by cosine similarity and adds image priors (Geiping et al., 2020).

In the lab (`src/dllabs/grads/leakage.py`, `recover_batch`), the network has one hidden layer of 128 units and is untrained. The attacker uses DLG with the squared distance above and Adam. Unless an option says otherwise, the attacker knows the labels, the hidden units use the sigmoid, and the images of a batch show different digits. Each of these is an assumption about the attacker or the model, and the lab's grid varies them one at a time. The threat model matters here as much as for attacks on inputs: a server that only observes the gradients (**honest-but-curious**) is a different adversary from one that also chooses the weights it sends (**malicious server**, module M8; Fowl et al., 2022).

## PSNR

The quality of a recovered or reconstructed image $\hat x$ against the true image $x$ is measured by the **peak signal-to-noise ratio**, in decibels (dB). For pixels in $[0, 1]$,
$$\mathrm{PSNR}(\hat x, x) = 10 \log_{10} \frac{1}{\mathrm{MSE}(\hat x, x)}, \qquad \mathrm{MSE}(\hat x, x) = \frac{1}{n} \sum_{i=1}^{n} (\hat x_i - x_i)^2 .$$
(For pixels in $[0, M]$ the numerator is $M^2$, the squared peak value.) Higher is better. Lecture 7 notes (§3.4 and §3.5) report results of denoising and super-resolution in this unit. Every halving of the MSE adds about 3 dB, and dividing it by 10 adds 10 dB. A perfect copy has infinite PSNR; in practice a numerically exact recovery shows as a very large value. For digits, which are mostly black, a uniform grey image at the mean brightness of a digit (about 0.13) has an MSE near $0.1$, the variance of the pixels, and scores about 10 dB. The lab's `quality_of_recovery` compares each private image with the closest recovered one.

## Higher-order gradients and double backpropagation

A gradient computed by automatic differentiation is itself the result of a computation, so it can be differentiated again. This gives **higher-order derivatives**: the derivative of a gradient is a second derivative. Differentiating, with respect to the weights, a quantity that contains a gradient with respect to the input is called **double backpropagation** (Drucker and LeCun, 1992): one backward pass computes the inner gradient, a second one differentiates through it. In PyTorch the inner gradient must be computed with `create_graph=True` (lecture 4.2, slide *Higher-order derivatives*; Lecture 4 notes, §2.4). Lecture 10.3 trains a normalising flow in this way: its loss contains the derivative of the network with respect to its input.

For a penalty $R(\theta) = \lVert \nabla_x L(x; \theta) \rVert^2$, the chain rule gives
$$\nabla_\theta R = 2 \, \Big( \frac{\partial^2 L}{\partial \theta \, \partial x} \Big) \nabla_x L ,$$
a mixed second derivative (a matrix of size weights by inputs) applied to a vector. Automatic differentiation computes this product directly, without ever forming the matrix, at a cost of a few gradient computations.

The same mechanism gives the **Hessian-vector product** $H v$ for the Hessian $H$ of the loss with respect to the weights, as the gradient of $\nabla_\theta L^\top v$ (Pearlmutter, 1994; Lecture 4 notes, Exercise 5). Differentiating through a gradient is also what the DLG objective above requires. The code is in `src/dllabs/grads/double_backprop.py`.

## Input-gradient regularisation and double backpropagation

**Input-gradient regularisation** adds to the training loss a penalty on the size of the input gradient, with a weight $\lambda$:
$$L_{\text{total}}(\theta) = \frac{1}{B} \sum_{i=1}^{B} \ell(x_i, y_i; \theta) \; + \; \lambda \, \frac{1}{B} \sum_{i=1}^{B} \big\lVert \nabla_{x_i} \ell(x_i, y_i; \theta) \big\rVert_2^2 ,$$
where $\lVert \cdot \rVert_2^2$ is the squared L2 norm, the sum of squares of all its entries. A small input gradient means that, to first order, a small change of the input changes the loss little. Training it needs double backpropagation (Drucker and LeCun, 1992); Ross and Doshi-Velez (2018) studied it as a defence against adversarial examples.

## Per-example gradients as data

The gradient of the loss of one training example, $\nabla_\theta \ell(x_i, y_i; \theta)$, is a vector with one entry per weight. Its size and direction carry information about the example and its relation to the model, and several methods use them. Scores built from the size of per-example gradients early in training have been used to find examples that are important, hard, or mislabelled (Paul et al., 2021). Methods of **data attribution**, such as influence functions (Koh and Liang, 2017) and TracIn (Pruthi et al., 2020), compare the gradient of a training example with the gradient of a test prediction, to estimate how much that training example pushed the prediction.

In the lab's Part 5, the score of example $i$ is the L2 norm of the gradient of its loss with respect to the weights of the last layer, $\lVert (p - \operatorname{onehot}(y)) \, h^\top \rVert$, computed by `per_example_output_gradient_size` in `src/dllabs/grads/double_backprop.py`. The norm of an outer product $a b^\top$ is $\lVert a \rVert \, \lVert b \rVert$.

## Saliency maps and their sanity checks

A **saliency map** shows, for one image, which pixels a class's logit $z_c$ is most sensitive to. The simplest is the absolute input gradient (Simonyan et al., 2014):
$$S_i = \Big| \frac{\partial z_c}{\partial x_i} \Big| .$$
Lecture 9.3 reads the map as a first-order Taylor expansion of the score, and explains why it is noisy: the gradient of a ReLU network is piecewise constant and shattered (lecture 6.5). Many variants exist; **gradient times input** multiplies the gradient by the pixel value, $x_i \, \partial z_c / \partial x_i$; for a linear model it splits the score exactly among the pixels, apart from the bias. Lecture 9.3 also shows SmoothGrad, guided backpropagation, Grad-CAM and integrated gradients (Lecture 9 notes, §3.3 to §3.6). The lab's Part 1 pictures labelled "sensitivity" are the plain map, computed by `saliency` in `src/dllabs/grads/input_grad.py`.

A map that looks plausible need not depend on the model. Adebayo et al. (2018) proposed **sanity checks**: if a map explains the model, it should change when the model changes. In the **model randomisation test** the trained weights are replaced by random ones (all layers, or only the last ones) and the new maps are compared with the old; in the **data randomisation test** the model is trained on randomly permuted labels. The comparison uses a similarity between maps, such as the **rank correlation** (Spearman): the correlation between the rankings of the pixels by the two maps, 1 for the same order and about 0 for unrelated orders. Module M3 runs the model randomisation test; lecture 9.3 shows it on its own MNIST convnet (slide *Sanity check: randomize the weights*).

## Certified robustness and interval bound propagation

A **certificate** is a proof that no change in the threat model alters the prediction of a given input. The fraction of test inputs that are both correctly classified and certified at budget $\varepsilon$ is the **certified accuracy**, a lower bound on the robust accuracy; the accuracy left by an attack is an upper bound. The true robust accuracy lies between them.

**Interval bound propagation** (IBP; Gowal et al., 2018) computes a certificate by pushing a box through the network. The allowed inputs form a box, $x_i - \varepsilon \le x'_i \le x_i + \varepsilon$ (intersected with $[0, 1]$). Each layer maps a box of inputs to a box that contains all its possible outputs:

- for an affine layer $W h + b$, each output's lowest and highest values over the box can be computed exactly;
- for an increasing activation such as ReLU, the interval $[l, u]$ maps to $[\operatorname{relu}(l), \operatorname{relu}(u)]$.

At the end, if the lowest possible logit of the true class is above the highest possible logit of every other class, no input in the box can change the prediction, and the input is certified. A tighter test uses the fact that the last layer is affine: the **margin** $z_y - z_c = (w_y - w_c)^\top h + (b_y - b_c)$ is one affine function of the last layer's input $h$, so its lowest value over the box of $h$ can be computed exactly, rather than from two logits bounded separately, which may take their extremes at different inputs (Gowal et al., 2018). The bounds are always valid: every output the network can reach lies inside the final box. Gowal et al. (2018) also train networks with the bound in the loss, so that the training itself takes the certificate into account. Lecture 11.2 builds another layer-by-layer bound, on the Lipschitz constant of a network: with activations such as ReLU, the product of the largest singular values of its linear layers (Lecture 11 notes, §3.5). The code is in `src/dllabs/grads/bounds.py`; module M9 uses it.

## Names you will meet

| Name | What it is |
|---|---|
| Reverse-mode automatic differentiation | One backward pass gives the gradient of a scalar with respect to every leaf |
| Adversarial example | A slightly changed input that the model gets wrong (Szegedy et al., 2014) |
| Perturbation budget $\varepsilon$ | The radius of the allowed changes in the threat model |
| FGSM | One signed gradient step of size $\varepsilon$ (Goodfellow et al., 2015) |
| PGD | Several signed steps, each followed by projection onto the allowed set (Madry et al., 2018) |
| Adversarial training | Training on adversarial examples (Madry et al., 2018) |
| Activation maximisation | Optimising the input to make one output large (Erhan et al., 2009) |
| Total variation | A penalty on differences between neighbouring pixels |
| Feature inversion | Optimising an input whose activations at a layer match given ones (Mahendran and Vedaldi, 2015) |
| Federated learning | Training across clients that share updates, not data (McMahan et al., 2017) |
| DLG | Gradient inversion by matching gradients (Zhu et al., 2019) |
| iDLG | DLG with the label first read off the last layer's gradient (Zhao et al., 2020) |
| PSNR | $10 \log_{10}(1/\mathrm{MSE})$ in dB for pixels in $[0, 1]$ |
| Double backpropagation | Differentiating through a gradient (Drucker and LeCun, 1992) |
| Hessian-vector product | $Hv$ computed by differentiating $\nabla L^\top v$, without forming $H$ (Pearlmutter, 1994) |
| Saliency map | The input gradient of a class logit, shown as an image (Simonyan et al., 2014) |
| Sanity checks for saliency maps | Tests of whether a map changes with the model or the data (Adebayo et al., 2018) |
| SmoothGrad | A saliency map averaged over noisy copies of the input (Smilkov et al., 2017; lecture 9.3) |
| Integrated gradients | The input gradient averaged along a straight path from a baseline image, times the difference from it (Sundararajan et al., 2017; lecture 9.3) |
| Grad-CAM | A coarse map from the gradients of a class score with respect to the last convolutional layer (Selvaraju et al., 2017; lecture 9.3) |
| Transferability | Adversarial examples made on one network often fool another trained on the same task (Szegedy et al., 2014; lecture 9.4) |
| Certified accuracy | Fraction of inputs proven correct under every allowed change |
| IBP | Interval bound propagation (Gowal et al., 2018) |
| Hypernetwork | A network whose output is the weights of another network (Ha et al., 2017) |
| Surrogate gradient | A smooth stand-in for the derivative of a spike in the backward pass (Neftci et al., 2019) |
| Straight-through estimator | Treating a rounding or step as the identity in the backward pass (Bengio et al., 2013) |
| Influence functions | Estimating the effect of one training example on a prediction (Koh and Liang, 2017) |

## Further reading

- Baydin, Pearlmutter, Radul and Siskind (2018). "Automatic Differentiation in Machine Learning: a Survey." JMLR.
- Goodfellow, Shlens and Szegedy (2015). "Explaining and Harnessing Adversarial Examples." ICLR.
- Madry, Makelov, Schmidt, Tsipras and Vladu (2018). "Towards Deep Learning Models Resistant to Adversarial Attacks." ICLR.
- Olah, Mordvintsev and Schubert (2017). "Feature Visualization." Distill.
- Zhu, Liu and Han (2019). "Deep Leakage from Gradients." NeurIPS.
- Adebayo, Gilmer, Muelly, Goodfellow, Hardt and Kim (2018). "Sanity Checks for Saliency Maps." NeurIPS.
- Gowal et al. (2018). "On the Effectiveness of Interval Bound Propagation for Training Verifiably Robust Models."
