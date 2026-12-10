# The optimiser chooses the solution: theory

This note collects the background for the lab: what happens when a training problem has many exact solutions, the update rules of the optimisers used (gradient descent, momentum, Adam, sign descent), curvature and the stability of gradient descent, regularisation, double descent, grokking, losses with several terms, batch size, and a few ways of measuring uncertainty (ensembles, conformal prediction, the Laplace approximation). It recalls the lectures on gradient descent (3), optimisation (5) and depth (6), and uses the same symbols as the handout: weights $w$, learning rate $\eta$, loss $L$ or $f$.

## In the lectures

- Lecture 3.5, *Gradient descent*, with Lecture 3 notes, §5.1 *The method* and §5.2 *Behavior*: gradient descent from a local quadratic model, and a step that is too large makes it oscillate; Part 2 turns this into an exact limit.
- Lecture 5.2, *Stochastic gradient descent*, *Limitation of the gradient descent* and *Momentum and moment estimation*, with Lecture 5 notes, §2.1 *From gradient descent to mini-batches*, §2.3 *Momentum* and §2.4 *Adam*: mini-batch SGD, one learning rate for every direction, momentum and Adam, the three optimisers that Parts 1 and 2 run side by side. The slide *Mini-batch size and loss reduction* shows the effect of the batch size on training, the background of Part 6.
- Lecture 5 notes, §2.2 *The limitation of a single step size*, and Exercise 2: the condition on the learning rate under which gradient descent converges on a quadratic with several curvatures. Part 2 finds it on one weight, then meets it in a network.
- Lecture 2 notes, §2.4 *Regularization: a penalty on the coefficients*: ridge regression on polynomials, the fit that Part 3 uses with `--ridge`.
- Lecture 2.3, *Bias-variance dilemma*: the U-shaped test error against capacity that double descent (Part 3) goes beyond.
- Lecture 5.4, *L2 and L1 penalties*, with Lecture 5 notes, §4.1 *Penalties as priors*: the L2 penalty as a Gaussian prior on the weights, which the lecture also calls weight decay. A box at the end of the notes' §4, *weight decay is not an L2 penalty with Adam*, introduces AdamW.
- Lecture 5, Supplement, *Regularization and Adam: why L2 and adaptive steps clash, and how AdamW fixes it*, especially §1 *Recap: L2 penalty and weight decay are the same for SGD* and §4 *AdamW: decoupled weight decay*: why an L2 penalty and decoupled weight decay are the same for plain SGD and differ for Adam; the background of module M1 and of the AdamW used in Part 4.
- Lecture 6.1, *Benefits of depth*, slide *Over-parametrization often helps*, with Lecture 6 notes, §1.6 *Over-parametrization often helps*: the same random-features experiment as Part 3 (random ReLU features, minimum-norm fit). The box at the end of §1.6 explains the peak at the interpolation threshold and adds a remark on gradient descent started at zero, the subject of Part 1.
- Lecture 14.3, *Pre-training*, slides *The recipe, from GPT-3 to today* and *Batch size, counted in tokens*, with Lecture 14 notes, §3.4 *The optimization recipe* and §3.5 *Batch size*: AdamW as large language models use it (β₂ = 0.95, decay on the weight matrices only, a learning rate warmed up then decayed, gradient clipping), and the critical batch size. Background for Parts 4 and 6.
- Lecture 4 notes, Exercise 5 (Hessian-vector products), and Lecture 11.2, *Spectral normalization*, with Lecture 11 notes, §3.5 *Spectral normalization*: a Hessian times a vector for the cost of about two gradients, and power iteration for a largest singular value. Together they give the sharpness of Part 2 without forming the Hessian.

What this lab adds: which of the many exact solutions each optimiser and starting point returns (implicit bias), of which the lecture notes treat one case; how the sharpness of a network meets the stability limit (the edge of stability); generalisation long after the training set is fitted (grokking); losses with several terms and their trade-offs; a fair comparison of batch sizes; and measures of uncertainty (ensembles, conformal prediction, the Laplace approximation). None of these is in the lectures. Part 3 runs lecture 6's experiment on a regression problem, then changes two things the lecture kept fixed.

| In the lectures | In this lab |
|---|---|
| $\eta$, "the learning rate", also `step size` on lecture 5.2's slide | $\eta$, the learning rate (`--lr`); we use only that name |
| $w_{t+1} = w_t - \eta \nabla \mathscr{L}(w_t)$ | $w_{k+1} = w_k - \eta \nabla L(w_k)$: step index $k$, loss $L$ |
| Mini-batch step $w_{t+1} = w_t - \eta \sum_{b=1}^{B} \nabla \ell_{n(t,b)}(w_t)$, a sum over the batch (Lecture 5 notes, §2.1) | the mean over the batch, $\frac{1}{B} \sum$, as PyTorch's default losses take; the sum is the mean with a learning rate $B$ times larger |
| Curvatures $\lambda_i$ and $\lambda_{\max}$ of the quadratic $\frac{1}{2} \sum_i \lambda_i w_i^2$ (Lecture 5 notes, §2.2) | curvature $c$; for a network, the eigenvalues of the Hessian $H$, the largest being the sharpness $\lambda_{\max}(H)$. A $\lambda$ alone is the strength of a penalty or of weight decay |
| Momentum $u_t = \gamma u_{t-1} + \eta g_t$, $w_{t+1} = w_t - u_t$ (learning rate inside the buffer; Lecture 5 notes, §2.3) | $v_k = \beta v_{k-1} + g_k$, $w_k = w_{k-1} - \eta v_k$ (outside, as in PyTorch): $\beta$ is the lecture's $\gamma$; the steps agree while $\eta$ is fixed |
| Adam's second moment $v_t$, $\hat v_t$ (lectures 5 and 14) | $s_k$, $\hat s_k$ (the code calls it `v`); our $v$ is the momentum velocity |
| L2 penalty $\lambda \lVert w \rVert^2$, gradient $2 \lambda w$ (lecture 5.4 and Lecture 5 notes, §4.1) | $\frac{\lambda}{2} \lVert w \rVert^2$, gradient $\lambda w$, as in the Supplement and PyTorch's `weight_decay` |
| "Weight decay", the name lecture 5.4 gives the L2 penalty | the L2 penalty; here weight decay means shrinking the weights outside the optimiser (decoupled), as in AdamW |
| AdamW's decay strength $\lambda'$ (Lecture 5 notes, §4), $\lambda$ (Supplement, Lecture 14 notes) | $\lambda$ (`--weight-decay`) |
| Ridge strength $\rho$ (lecture 2 notes) | $\lambda$ (`--ridge`) |
| $P$ features, $N$ samples, feature matrix $F$ of size $N \times P$, targets $Z$ (Lecture 6 notes, §1.6) | $p$ features, $n$ points, $F$ of size $n \times p$, targets $y$ |
| $b$, a bias | in $A w = b$, $b$ holds the targets |

## Gradient descent and underdetermined problems

**Gradient descent** with learning rate $\eta$ updates the weights by
$$w_{k+1} = w_k - \eta \, \nabla L(w_k), \qquad k = 0, 1, 2, \dots$$
starting from an initialisation $w_0$. Lecture 3 notes, §5.1, derive this rule as the minimum of a local quadratic model of the loss. The learning rate is the `--lr` option of the lab's scripts. Plain gradient descent on the whole training set at every step is called **full-batch** gradient descent; stochastic gradient descent (SGD) uses a mini-batch instead (see [Batch size and epochs](#batch-size-and-epochs)).

A linear least-squares problem asks for weights $w \in \mathbb{R}^d$ with $A w = b$, where $A$ is an $n \times d$ matrix (one row per training example) and $b \in \mathbb{R}^n$ the targets. The loss is the squared error
$$f(w) = \tfrac{1}{2} \lVert A w - b \rVert^2, \qquad \nabla f(w) = A^\top (A w - b).$$
When there are fewer equations than unknowns ($n < d$) and the rows of $A$ are linearly independent, the problem is **underdetermined**: infinitely many $w$ give $f(w) = 0$. If $w^\star$ is one solution and $u$ is any vector in the **null space** of $A$ ($A u = 0$), then $w^\star + u$ is another. The training loss alone cannot tell these solutions apart, but their predictions on new inputs differ.

Over-parameterised networks are in the same situation: they usually have more weights than training examples and can fit the training set in many ways.

## Implicit bias of gradient descent

When many weight vectors minimise the training loss, the one that training returns can depend on the training set-up as well as on the loss. This preference, which no term of the loss expresses, is called the **implicit bias** (or implicit regularisation) of the optimiser. A regulariser added to the loss, such as the L2 penalty below, is by contrast an **explicit** bias.

Implicit bias is one of the standard explanations of why over-parameterised networks can generalise even without explicit regularisation (Zhang et al., 2017). For linear least squares it can be worked out exactly; that is the second half of the lab's derivation, and the box at the end of Lecture 6 notes, §1.6, states the result.

## Minimum-norm solution

Among all solutions of an underdetermined system $A w = b$, the **minimum-norm solution** is the one of smallest Euclidean (L2) norm:
$$w^{+} = \arg\min_{w} \lVert w \rVert \quad \text{subject to} \quad A w = b.$$
It is unique. It is computed with the **pseudoinverse** (Moore-Penrose inverse) $A^{+}$: $w^{+} = A^{+} b$, which is `torch.linalg.pinv(A) @ b`. When the system has no exact solution (more equations than unknowns), $A^{+} b$ is the least-squares solution instead; when it has several, it is the least-squares solution of smallest norm. The lab's `which_solution` computes $w^{+}$ directly and reports how far each optimiser's result is from it; `double_descent` uses the pseudoinverse to fit its models.

![In the plane of two weights, the line of all solutions of one equation, circles of equal norm around the origin, and the point where the smallest circle touches the line.](figures/optimiser-minimum-norm.svg)

*Every point of the blue line fits the data; $w^{+}$ is the one on the smallest circle around the origin.*

## Momentum, Adam and sign descent

All three are in `src/dllabs/optim/updates.py`, written for one tensor of weights $w$ with gradient $g_k = \nabla L(w_{k-1})$ at step $k = 1, 2, \dots$

**Momentum** (heavy-ball form, as in PyTorch's `SGD(momentum=β)`) keeps a running sum of past gradients, the velocity $v$:
$$v_k = \beta \, v_{k-1} + g_k, \qquad w_k = w_{k-1} - \eta \, v_k, \qquad v_0 = 0.$$
In a direction where the gradient stays the same, $v_k$ approaches $g / (1 - \beta)$, so with $\beta = 0.9$ the steps become ten times larger than those of plain gradient descent at the same $\eta$. This is why the lab's valley runs momentum with a tenth of the learning rate of plain descent. In directions where the gradient changes sign from step to step, the terms partly cancel. Lecture 5 notes, §2.3, write the same update with the learning rate inside the velocity (see the table above) and derive the factor $1/(1 - \beta)$ in Exercise 3.

**Adam** (Kingma and Ba, 2015) keeps running averages of the gradient and of its elementwise square, and divides one by the square root of the other, coordinate by coordinate:
$$m_k = \beta_1 m_{k-1} + (1 - \beta_1) g_k, \qquad s_k = \beta_2 s_{k-1} + (1 - \beta_2) g_k^2,$$
$$\hat m_k = \frac{m_k}{1 - \beta_1^k}, \qquad \hat s_k = \frac{s_k}{1 - \beta_2^k}, \qquad w_k = w_{k-1} - \eta \, \frac{\hat m_k}{\sqrt{\hat s_k} + \epsilon},$$
with $m_0 = s_0 = 0$ and defaults $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$. (The code calls $s$ `v`.) Adam without its running average of the gradient and without bias correction, the step $\eta \, g_k / (\sqrt{s_k} + \epsilon)$, is **RMSProp** (Tieleman and Hinton, 2012). The divisions by $1 - \beta^k$ are the **bias correction**: they undo the pull towards the zero starting values in the first steps (a box in Lecture 5 notes, §2.4, works it out). Large language models train with $\beta_2 = 0.95$ instead: with a short average, $s$ follows a sudden change in the size of the gradients, where a slow one stays too small and makes the steps too large (Lecture 14 notes, §3.4).

**Sign descent** keeps only the sign of each coordinate of the gradient:
$$w_k = w_{k-1} - \eta_k \, \operatorname{sign}(g_k),$$
so every coordinate moves by the same amount $\eta_k$. The lab uses a learning rate that decreases as $\eta_k = \eta / \sqrt{k}$. It has been studied as an optimiser in its own right (signSGD; Bernstein et al., 2018).

## Curvature, Hessian and sharpness

The **curvature** of a function of one variable is its second derivative: for $f(w) = \frac{c}{2} w^2$ it is $c$. For a loss of many weights, the second derivatives form the **Hessian**, the symmetric $d \times d$ matrix
$$H_{ij} = \frac{\partial^2 L}{\partial w_i \, \partial w_j}.$$
The curvature in a direction given by a unit vector $u$ is $u^\top H u$. Its largest value over all directions is the largest eigenvalue $\lambda_{\max}(H)$, reached along the corresponding eigenvector. This number is called the **sharpness** of the loss at $w$. A large sharpness means the loss bends steeply in at least one direction; a small one means the region is flat in every direction.

![Elliptical level lines of a loss around a minimum with the two eigenvectors of the Hessian, and the loss along each eigenvector drawn as a steep and a shallow parabola.](figures/optimiser-curvature.svg)

*The level lines are closest together along $u_1$, where the loss bends most: that curvature is the sharpness.*

Example: the lab's valley $f(x, y) = (25 x^2 + y^2) / 2$ has the constant Hessian $\operatorname{diag}(25, 1)$, so its sharpness is 25, along the $x$ axis.

Lecture 5 notes, §2.2, use the same kind of example, a quadratic $\frac{1}{2} \sum_i \lambda_i w_i^2$ whose curvatures are the $\lambda_i$, and lecture 5.2 draws gradient descent on it.

For a network with thousands of weights the Hessian is never formed. Its largest eigenvalue can still be computed from products of the Hessian with vectors, which cost about as much as two gradients (Lecture 4 notes, Exercise 5), by power iteration, the method lecture 11.2 uses for the largest singular value of a weight matrix; `largest_curvature` in `src/dllabs/grads/double_backprop.py` does it, and the lab "Gradients beyond training" looks at how.

## Stability of gradient descent

Near a minimum $w^\star$, the loss is close to a quadratic, $L(w) \approx L(w^\star) + \frac{1}{2} (w - w^\star)^\top H (w - w^\star)$. On a quadratic, whether gradient descent converges or diverges depends only on the learning rate and the eigenvalues of $H$; for a given learning rate there is a largest sharpness at which it is still stable. The handout calls this threshold the **limit**, and the first step of the lab's derivation finds it; Lecture 5 notes, §2.2 and Exercise 2, work it out for a quadratic with several curvatures.

The condition is exact for a quadratic, whose Hessian is the same everywhere. For a network, the Hessian changes as the weights move, so the condition holds only locally. The reason is that a network's output is not linear in its weights. With one input $x$ and two weights in a row, the output is $abx$ and the loss $(abx - y)^2$ has $\partial^2 L / \partial a^2 = 2 b^2 x^2$: the curvature along one weight depends on the others. In a deep network each weight acts through the weights of the layers around it and through the pattern of active ReLU units, so $H$ depends on $w$. The linear least-squares loss $f$ above has $H = A^\top A$ at every $w$.

## Edge of stability
<!-- after: step_size -->

Cohen et al. (2021) trained networks with full-batch gradient descent and measured the sharpness throughout training. They called **edge of stability** the regime in which the sharpness stays at about the stability limit of the learning rate in use while the training loss keeps decreasing over long time scales, though not monotonically from one step to the next.

The lab's `sharpness` script trains a small tanh network on 500 digits with the squared error, as Cohen et al. did, and prints the sharpness every 100 steps.

## Double descent and random features
<!-- after: peak -->

**Random features.** A random-features model is a linear model on top of fixed, randomly chosen nonlinear features (Rahimi and Recht, 2007). In the lab, each input $x \in \mathbb{R}^m$ is mapped to $p$ features
$$\phi_j(x) = \operatorname{relu}(v_j^\top x), \qquad j = 1, \dots, p,$$
where the vectors $v_j$ are drawn once from a Gaussian with variance $1/m$ per entry and never trained. Only the output weights $a$ of the prediction $\hat y(x) = \sum_j a_j \phi_j(x)$ are fitted, by least squares on the $n \times p$ feature matrix $F$ of the training points. The model is equivalent to a network with one hidden layer whose first layer is frozen at its initialisation. Its number of parameters is $p$, and it can be varied freely.

**Double descent.** Classical accounts of the bias-variance trade-off (lecture 2.3) describe a U-shaped test error against model size: too small underfits, too large overfits. **Double descent** (Belkin et al., 2019) is the name for a test-error curve that decreases, rises to a peak, and then decreases again as the model grows. It has been observed in linear models, random-features models and deep networks (Nakkiran et al., 2020). The peak is at the **interpolation threshold**, the size at which the model can just fit the training points. The box at the end of Lecture 6 notes, §1.6, explains it with the smallest singular value of $F$: when $p = n$ the matrix is square and nearly singular, and $F^{+}$ multiplies whatever in the targets the features cannot fit by a huge factor. The box names the noise; the same factor applies to any part of the true function that $p$ random features cannot represent. Schaeffer et al. (2023) give the full account using linear regression only.

## Regularisation: ridge and weight decay

A **regulariser** is a term added to the loss, or a change to the update, that favours some solutions over others independently of the data.

**L2 penalty and ridge regression.** The L2 penalty adds $\frac{\lambda}{2} \lVert w \rVert^2$ to the loss, with a strength $\lambda \ge 0$. For least squares, the penalised problem
$$\min_w \; \lVert F w - y \rVert^2 + \lambda \lVert w \rVert^2$$
is **ridge regression**. Its solution is unique for any $\lambda > 0$, even when there are more features than points:
$$w_\lambda = (F^\top F + \lambda I)^{-1} F^\top y.$$
This is what `double_descent --ridge` computes. As $\lambda \to 0$, $w_\lambda$ tends to the minimum-norm least-squares solution $F^{+} y$.

Lecture 5.4 (Lecture 5 notes, §4.1) derives the L2 penalty from a Gaussian prior on the weights, writing it $\lambda \lVert w \rVert^2$ (see the table above).

**Weight decay** shrinks the weights by a fixed fraction at every update, in addition to the optimiser's step:
$$w_k = w_{k-1} - \eta \, (\text{optimiser's step}) - \eta \lambda \, w_{k-1}.$$
With an L2 penalty, the gradient of the penalty, $\lambda w$, is added to the gradient of the loss, and the sum passes through the optimiser. **Decoupled weight decay** applies the shrinking outside the optimiser, as written above. Adam with decoupled weight decay is **AdamW** (Loshchilov and Hutter, 2019):
$$w_k = w_{k-1} - \eta \left( \frac{\hat m_k}{\sqrt{\hat s_k} + \epsilon} + \lambda \, w_{k-1} \right).$$
In PyTorch, `torch.optim.AdamW(params, lr, weight_decay=λ)` implements this; the `weight_decay` option of `torch.optim.Adam` and `torch.optim.SGD` instead adds $\lambda w$ to the gradient, which is an L2 penalty. The lab's `delayed_generalisation` uses AdamW, and module M1 compares the two forms. The Supplement to lecture 5 explains the difference in detail. Large language models are trained with AdamW, with the decay applied to the weight matrices only, not to biases and normalisation gains (Lecture 14 notes, §3.4).

## Grokking
<!-- after: decides -->

**Grokking** (Power et al., 2022) is the name for generalisation that appears long after a network has fitted its training set: training accuracy reaches 100% early, test accuracy stays low for a long time, then rises.

The task in the lab is **addition modulo $P$** with $P = 53$: the input is a pair $(a, b)$ with $a, b \in \{0, \dots, 52\}$, the label is $(a + b) \bmod 53$, a class among 53. There are $53^2 = 2809$ pairs; half of them, chosen at random, are the training set and the other half the test set. Each number has a learned embedding of 64 entries; the two embeddings are concatenated and passed through one hidden layer of 256 ReLU units to 53 logits, trained with cross-entropy and AdamW. Chance accuracy is $1/53 \approx 1.9\%$.

Several explanations of grokking have been proposed and none is settled. Prieto et al. (2025) study what happens to the logits and the weights after the training set is fitted, which is the subject of module M6.

## Several objectives and the Pareto front

A loss with several terms, such as two tasks sharing one network, is a **multi-objective** problem: minimise $f_1(w), \dots, f_m(w)$ at once. In general no $w$ minimises all of them. A point $w$ is **Pareto optimal** if no other point is at least as good on every objective and strictly better on one. The set of Pareto-optimal points is the Pareto set, and their values $(f_1(w), \dots, f_m(w))$ form the **Pareto front**: the best trade-offs available.

The usual way to train on several objectives is a **weighted sum** (scalarisation), $\sum_i \alpha_i f_i(w)$ with weights $\alpha_i > 0$, often summing to 1. The lectures use such sums without the name: a loss plus a penalty $\lambda \lVert w \rVert^2$ (lecture 5.4), or a language-model loss plus a load-balancing loss weighted by $\alpha$ in a mixture of experts (Lecture 15 notes, §4.2). A minimiser of a weighted sum with positive weights is Pareto optimal. The lab's `two_tasks` uses $\alpha \, L_1 + (1 - \alpha) \, L_2$, with $\alpha$ the `--weight` option.

Two objectives **conflict** on shared weights when their gradients point in opposing directions. The angle between two gradients $g_1, g_2$ is measured by the cosine
$$\cos \theta = \frac{g_1^\top g_2}{\lVert g_1 \rVert \, \lVert g_2 \rVert} \in [-1, 1],$$
which is negative when a step that helps one objective, to first order, hurts the other. **PCGrad** (projecting conflicting gradients; Yu et al., 2020) is one method that changes the gradients themselves: when $g_1^\top g_2 < 0$, it replaces each by its projection onto the plane perpendicular to the other,
$$g_1 \leftarrow g_1 - \frac{g_1^\top g_2}{\lVert g_2 \rVert^2} \, g_2, \qquad g_2 \leftarrow g_2 - \frac{g_1^\top g_2}{\lVert g_1 \rVert^2} \, g_1,$$
both computed from the original $g_1$ and $g_2$, and steps along their sum (the lab uses their mean). It is the `--surgery` option of module M4.

The **multiple-gradient descent algorithm** (MGDA; Désidéri, 2012; used for deep multi-task learning by Sener and Koltun, 2018) chooses the shortest vector in the convex hull of the gradients: for two tasks, the shortest $a \, g_1 + (1 - a) \, g_2$ with $0 \le a \le 1$. Every vector $d$ of the hull has $d^\top d_{\min} \ge \lVert d_{\min} \rVert^2$ for the shortest one $d_{\min}$, so $g_1^\top d_{\min} \ge 0$ and $g_2^\top d_{\min} \ge 0$: to first order, a small step against $d_{\min}$ raises neither loss. When $d_{\min} = 0$, no direction lowers both, and the point is called Pareto stationary.

## Batch size and epochs

**Stochastic gradient descent** estimates the gradient from a **mini-batch** of $B$ examples drawn from the $N$ training examples:
$$\hat g = \frac{1}{B} \sum_{i \in \text{batch}} \nabla \ell_i(w).$$
Each such estimate gives one **update** (one step, or iteration). An **epoch** is one pass over the training set, $N$ examples. The estimate $\hat g$ is unbiased, and its variance falls like $1/B$: a larger batch gives a less noisy gradient at a higher cost per update. Lecture 5 notes, §2.1, write the update with the sum over the batch instead of the mean, which only rescales the learning rate. For large language models, Lecture 14 notes, §3.5, model the trade-off between the batch size and the number of updates with a **critical batch size** (McCandlish et al., 2018).

## Sharpness-aware minimisation

**Sharpness-aware minimisation** (SAM; Foret et al., 2021) aims for flat regions of the loss by minimising the worst loss in a small ball around the weights, $\max_{\lVert \delta \rVert \le \rho} L(w + \delta)$. To first order the worst point is in the direction of the gradient, so one SAM update is
$$\hat\delta = \rho \, \frac{\nabla L(w)}{\lVert \nabla L(w) \rVert}, \qquad w \leftarrow w - \eta \, \nabla L(w + \hat\delta).$$
It costs two gradient computations per update. The radius $\rho$ is the `--radius` option of module M3; $\rho = 0$ is ordinary SGD. Whether low sharpness causes good generalisation is debated: Andriushchenko et al. (2023) find that sharpness and generalisation are often not related in modern settings.

## Ensembles

An **ensemble** trains several models, its **members**, and combines their predictions, usually by averaging. Deep ensembles (Lakshminarayanan et al., 2017) train the same network from different random initialisations (and different orders of the data). For a regression input $x$ with member predictions $\hat y_1(x), \dots, \hat y_M(x)$, the ensemble prediction and the members' **disagreement** are
$$\bar y(x) = \frac{1}{M} \sum_{m=1}^{M} \hat y_m(x), \qquad \sigma(x) = \sqrt{\frac{1}{M} \sum_{m=1}^{M} \big(\hat y_m(x) - \bar y(x)\big)^2 }.$$
The disagreement is used as a measure of uncertainty. An ensemble keeps several of the many models that fit the same data instead of picking one.

## Conformal prediction

**Conformal prediction** turns the predictions of any trained model into **prediction sets** (intervals, for regression) that contain the true answer with a chosen probability $1 - \alpha$, for example 90%, with no assumption on the model (Vovk et al., 2005; Angelopoulos and Bates, 2021). The fraction of sets that contain the true answer is the **coverage**; the lab's output calls it the hit rate.

**Split conformal prediction**, the version used in the lab, needs a **calibration split**: $n$ labelled examples $(x_i, y_i)$ not used in training. The steps are:

1. Choose a **score** $s(x, y)$ that is large when $y$ is a poor answer for $x$. For regression, $s(x, y) = |y - \hat y(x)|$; scaled by the ensemble disagreement, $s(x, y) = |y - \bar y(x)| / \sigma(x)$.
2. Compute the scores $s_1, \dots, s_n$ of the calibration examples, and take as threshold $\hat q$ the $\lceil (n + 1)(1 - \alpha) \rceil$-th smallest of them.
3. For a new input $x$, the prediction set is every answer whose score is at most $\hat q$: the interval $\hat y(x) \pm \hat q$ for the first score, $\bar y(x) \pm \hat q \, \sigma(x)$ for the scaled one.

**The guarantee.** If the calibration examples and the new example $(x, y)$ are **exchangeable** (for instance, drawn independently from the same distribution), then
$$P\big(y \in C(x)\big) \ge 1 - \alpha,$$
where the probability is over the calibration split and the new example together. Nothing is assumed about how good the model is: a poor model gives wide sets, not a broken guarantee. The code is in `src/dllabs/metrics/conformal.py`, and `conformal_quantile` computes $\hat q$.

**Classification.** For a classifier with predicted probabilities $p_1(x), \dots, p_K(x)$, a set lists the classes that cannot be ruled out. The simplest score is $s(x, y) = 1 - p_y(x)$, which gives the set of classes with $p_k(x) \ge 1 - \hat q$ (the lab's naive sets). **Adaptive prediction sets** (APS; Romano et al., 2020) instead add classes from the most probable down until their total probability passes a threshold; the randomised version breaks ties at the boundary with a uniform random number, so that the coverage is exact on average.

## Laplace approximation

A **Bayesian neural network** treats the weights as random, with a prior $p(w)$, and predicts by averaging over the posterior $p(w \mid \mathcal{D})$ given the training data $\mathcal{D}$. The posterior of a network cannot be computed exactly. The **Laplace approximation** replaces it by a Gaussian centred at the trained weights $w^\star$ (a minimum of the regularised loss $-\log p(\mathcal{D} \mid w) - \log p(w)$), with covariance the inverse of the Hessian of that loss at $w^\star$:
$$p(w \mid \mathcal{D}) \approx \mathcal{N}\big(w^\star, \, H^{-1}\big).$$
Directions in which the loss is sharp get little posterior variance, flat directions get a lot. In practice the Hessian is approximated, and often only the last layer is treated this way (Daxberger et al., 2021). The method goes back to MacKay (1992).

## Names you will meet

| Name | What it is |
|---|---|
| Implicit bias | The preference of an optimiser among solutions that the loss does not express |
| Minimum-norm solution | The solution of smallest L2 norm, $A^{+} b$ |
| Sharpness | The largest eigenvalue of the Hessian of the loss |
| Power iteration | Multiplying a vector by a matrix again and again to find its largest eigenvalue; with Hessian-vector products, it gives the sharpness (lecture 11.2 uses it for spectral normalisation) |
| Edge of stability | A regime of full-batch training described by Cohen et al. (2021); see its section, after Part 2 |
| Random features | A linear model on fixed random nonlinear features (Rahimi and Recht, 2007) |
| Double descent | How test error behaves as the number of parameters passes the number of training points (Belkin et al., 2019); see its section, after Part 3 |
| Ridge regression | Least squares with an L2 penalty |
| Weight decay, AdamW | Shrinking the weights at every update; Adam with that shrinking decoupled from the adaptive step (Loshchilov and Hutter, 2019) |
| Grokking | Generalisation long after the training set is fitted (Power et al., 2022) |
| Pareto front | The set of best trade-offs between several objectives |
| PCGrad | Projecting conflicting task gradients onto each other's normal plane (Yu et al., 2020) |
| Sign descent, signSGD | Steps along the sign of the gradient (Bernstein et al., 2018) |
| SAM | Sharpness-aware minimisation: the gradient taken at the worst nearby point (Foret et al., 2021) |
| Linear scaling rule | Learning rate proportional to batch size (Goyal et al., 2017) |
| Critical batch size | Roughly the batch size below which a larger batch cuts the number of updates almost in proportion, and above which extra examples are mostly wasted (McCandlish et al., 2018; Lecture 14 notes, §3.5) |
| Deep ensemble | Several networks from different initialisations, averaged (Lakshminarayanan et al., 2017) |
| MC dropout | Dropout kept on at test time, predictions averaged over several passes (Gal and Ghahramani, 2016) |
| Conformal prediction | Prediction sets with guaranteed coverage under exchangeability (Vovk et al., 2005) |
| APS | Adaptive prediction sets for classification (Romano et al., 2020) |
| Laplace approximation | A Gaussian posterior around the trained weights, with the inverse Hessian as covariance (MacKay, 1992) |

## Further reading

- Cohen, Kaur, Li, Kolter and Talwalkar (2021). "Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability." ICLR.
- Schaeffer et al. (2023). "Double Descent Demystified: Identifying, Interpreting & Ablating the Sources of a Deep Learning Puzzle."
- Belkin, Hsu, Ma and Mandal (2019). "Reconciling modern machine-learning practice and the classical bias-variance trade-off." PNAS.
- Power, Burda, Edwards, Babuschkin and Misra (2022). "Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets."
- Loshchilov and Hutter (2019). "Decoupled Weight Decay Regularization." ICLR.
- Shallue, Lee, Antognini, Sohl-Dickstein, Frostig and Dahl (2019). "Measuring the Effects of Data Parallelism on Neural Network Training." JMLR.
- Angelopoulos and Bates (2021). "A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification."
- Daxberger, Kristiadi, Immer, Eschenhagen, Bauer and Hennig (2021). "Laplace Redux: Effortless Bayesian Deep Learning." NeurIPS.
