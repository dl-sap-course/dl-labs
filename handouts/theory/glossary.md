# Glossary

This glossary lists the terms of the course, one line each. Each line gives the plain words or abbreviations the handouts use next to the standard term, a one-sentence definition, and links to the sections of the theory notes that explain the term. The notes give the full definitions, formulas and context.

## A

- **Activation maximisation** (also: feature visualisation): changing the input by gradient ascent, with the weights fixed, so that a chosen output of the network becomes large, usually with an image prior as a regulariser. See [gradients](gradients.md#activation-maximisation).
- **Adam**: an optimiser that keeps running averages of the gradient and of its elementwise square and steps along the first divided by the square root of the second, coordinate by coordinate, after a bias correction that undoes the pull of the zero starting values. See [optimiser](optimiser.md#momentum-adam-and-sign-descent).
- **AdamW** (also: decoupled weight decay): Adam with weight decay applied outside the adaptive step, $w_k = w_{k-1} - \eta\,(\hat m_k / (\sqrt{\hat s_k} + \epsilon) + \lambda w_{k-1})$. See [optimiser](optimiser.md#regularisation-ridge-and-weight-decay).
- **Adaptive prediction sets** (also: APS): conformal prediction sets for classification that add classes from the most probable down until their total probability passes a threshold. See [optimiser](optimiser.md#conformal-prediction).
- **Addition modulo P**: a classification task whose input is a pair $(a, b)$ of numbers below $P$ and whose label is $(a + b) \bmod P$. See [optimiser](optimiser.md#grokking).
- **Adjoint method**: a way to compute the gradient of a simulation by solving a second equation backwards in time, without storing every step. See [differentiable](differentiable.md#names-you-will-meet).
- **Adversarial example**: an input $x + \delta$, with $\delta$ inside the threat model, that the model gets wrong although it gets $x$ right. See [gradients](gradients.md#adversarial-examples-and-threat-models).
- **Adversarial training**: training on adversarial examples, usually found by PGD, in place of clean ones. See [gradients](gradients.md#fgsm-and-pgd).
- **Alpha compositing**: blending colours from front to back, $C = \sum_i c_i \alpha_i \prod_{j<i}(1 - \alpha_j)$, so that nearer objects hide farther ones. See [differentiable](differentiable.md#gaussian-splatting-and-radiance-fields).
- **Annealing**: continuation in which a smoothing or noise parameter is lowered step by step, as in a soft edge that is sharpened during fitting or noise levels that decrease during sampling. See [differentiable](differentiable.md#continuation-and-annealing).
- **Automatic differentiation** (also: autograd; reverse-mode automatic differentiation): computing exact derivatives of a program by applying the chain rule to the operations it executes; in reverse mode, one backward pass gives the gradient of a scalar with respect to every leaf. See [gradients](gradients.md#automatic-differentiation-in-reverse-mode), [differentiable](differentiable.md#finite-differences-and-automatic-differentiation).

## B

- **Backpropagation** (also: backward pass): reverse-mode automatic differentiation of the loss, which computes its gradient with respect to the parameters (`loss.backward()`). See [gradients](gradients.md#automatic-differentiation-in-reverse-mode).
- **Backpropagation through time**: reverse-mode differentiation of a recurrence or simulation unrolled into one computation graph with a copy of the step per time step, evaluated one step at a time backwards; its memory grows with the number of steps; lecture 12.1 introduces it for recurrent networks. See [differentiable](differentiable.md#backpropagation-through-an-unrolled-simulation).
- **Basin of attraction**: the set of starting points from which gradient descent ends in a given minimum. See [differentiable](differentiable.md#non-convex-losses-and-multiple-initialisations).
- **Batch size**: the number $B$ of examples in a mini-batch. See [optimiser](optimiser.md#batch-size-and-epochs).
- **Bayesian neural network**: a network whose weights are treated as random, with a prior, and whose predictions average over the posterior given the training data. See [optimiser](optimiser.md#laplace-approximation).
- **Bézier curve** (also: quadratic Bézier curve): the curve $B(t) = (1-t)^2 P_0 + 2t(1-t) P_1 + t^2 P_2$, which runs from $P_0$ to $P_2$ and is pulled towards the control point $P_1$. See [differentiable](differentiable.md#continuation-and-annealing).
- **Brax**: a differentiable rigid-body physics engine for robotics, written in JAX. See [differentiable](differentiable.md#names-you-will-meet).

## C

- **Certified accuracy**: the fraction of test inputs that are both classified correctly and certified at budget $\varepsilon$, a certificate being a proof that no change in the threat model alters the prediction; it is a lower bound on the robust accuracy. See [gradients](gradients.md#certified-robustness-and-interval-bound-propagation).
- **Chaos** (also: chaotic system; sensitive dependence on initial conditions): the behaviour of a deterministic system whose trajectories, started arbitrarily close together, separate quickly and soon become unrelated. See [differentiable](differentiable.md#chaos-and-sensitivity-to-initial-conditions).
- **Coefficient of restitution** (also: bounce): the factor $e \in [0, 1]$ by which a bounce reverses the vertical velocity, $v_y^+ = -e\,v_y^-$. See [differentiable](differentiable.md#bounces-and-the-coefficient-of-restitution).
- **Computational graph** (also: computation graph): the record of the operations that produced a value, which reverse-mode automatic differentiation walks backwards. See [gradients](gradients.md#automatic-differentiation-in-reverse-mode), [differentiable](differentiable.md#differentiable-programming).
- **Computed tomography** (also: CT): reconstructing a cross-section of a body from X-ray projections taken from many directions. See [differentiable](differentiable.md#computed-tomography-and-the-radon-transform).
- **Conflicting gradients** (also: conflict): two objectives conflict on shared weights when their gradients point in opposing directions, $g_1^\top g_2 < 0$. See [optimiser](optimiser.md#several-objectives-and-the-pareto-front).
- **Conformal prediction**: a method that turns the predictions of any trained model into prediction sets that contain the true answer with a chosen probability $1 - \alpha$, assuming only exchangeability; split conformal prediction takes its threshold from the scores of a separate calibration split. See [optimiser](optimiser.md#conformal-prediction).
- **Continuation**: solving an optimisation problem through a sequence of related problems that move from an easier version to the one wanted, each started from the previous solution. See [differentiable](differentiable.md#continuation-and-annealing).
- **Convex**: a loss is convex if the segment between any two points of its graph lies on or above the graph, so that it has no local minima other than the global one. See [differentiable](differentiable.md#non-convex-losses-and-multiple-initialisations).
- **Coordinate network** (also: implicit neural representation; INR; neural field): a network that takes a coordinate as input and returns the value of one signal there, so that its weights store that signal; the lab's plain network receives the raw coordinate. See [differentiable](differentiable.md#representations-of-an-unknown-function).
- **Coverage** (also: hit rate): the fraction of prediction sets that contain the true answer. See [optimiser](optimiser.md#conformal-prediction).
- **Critical batch size**: roughly the batch size below which a larger batch cuts the number of updates almost in proportion, and above which extra examples are mostly wasted (McCandlish et al., 2018). See [optimiser](optimiser.md#batch-size-and-epochs).
- **Cross-entropy loss** (also: cross-entropy): the loss $\ell = -\log p_y = -z_y + \log \sum_j e^{z_j}$ of an example with correct class $y$, the negative log-likelihood of the label. See [gradients](gradients.md#gradient-of-the-cross-entropy-with-respect-to-the-logits).
- **Curriculum**: training on easy examples first and harder ones later, a form of continuation. See [differentiable](differentiable.md#continuation-and-annealing).
- **Curvature**: the second derivative of a function; for a loss of many weights, the curvature in the direction of a unit vector $u$ is $u^\top H u$. See [optimiser](optimiser.md#curvature-hessian-and-sharpness).

## D

- **Data attribution**: estimating how much a training example pushed a prediction, by comparing the gradient of that example with the gradient of the prediction. See [gradients](gradients.md#per-example-gradients-as-data).
- **DDSP** (also: differentiable digital signal processing): keeping a classical synthesiser inside a differentiable program and learning only its controls, with a loss that compares spectrograms. See [differentiable](differentiable.md#harmonics-amplitudes-and-phases).
- **Deep ensemble**: an ensemble of copies of the same network trained from different random initialisations and data orders, with averaged predictions. See [optimiser](optimiser.md#ensembles).
- **Deep Leakage from Gradients** (also: DLG): gradient inversion by optimisation-based recovery: guessed inputs, and labels if unknown, are adjusted until the gradient they produce matches the shared gradient. See [gradients](gradients.md#gradient-inversion-in-federated-learning).
- **DeepONet**: a neural operator built from one network for the input function and one for the query point. See [differentiable](differentiable.md#names-you-will-meet).
- **Differentiable almost everywhere**: having a derivative everywhere except on a set of measure zero, as ReLU and branches such as `torch.where` do. See [differentiable](differentiable.md#differentiable-almost-everywhere).
- **Differentiable programming**: writing whole programs, networks or not, out of differentiable operations, so that gradient descent can adjust any number that goes into them. See [differentiable](differentiable.md#differentiable-programming).
- **Differentiable renderer** (also: renderer): a renderer, which turns a scene representation into an image, that also gives the derivative of every pixel with respect to the scene's parameters. See [differentiable](differentiable.md#differentiable-rendering-with-2d-gaussians).
- **Differentiable vector graphics**: a differentiable rasteriser for curves and shapes, used to fit vector drawings to images (Li et al., 2020). See [differentiable](differentiable.md#names-you-will-meet).
- **DiffTaichi**: a programming language for differentiable physical simulation. See [differentiable](differentiable.md#names-you-will-meet), [differentiable](differentiable.md#bounces-and-the-coefficient-of-restitution).
- **Double backpropagation**: differentiating, with respect to the weights, a quantity that itself contains a gradient, such as a penalty on the input gradient. See [gradients](gradients.md#higher-order-gradients-and-double-backpropagation).
- **Double descent**: the name Belkin et al. (2019) gave to a particular shape of the test-error curve plotted against model size. See [optimiser](optimiser.md#double-descent-and-random-features).

## E

- **Edge of stability**: a regime of full-batch gradient descent, named by Cohen et al. (2021), described by how the sharpness behaves relative to the stability limit of the learning rate during training. See [optimiser](optimiser.md#edge-of-stability).
- **Ensemble**: several trained models, its members, whose predictions are combined, usually by averaging; their disagreement, the standard deviation of their predictions, is used as a measure of uncertainty. See [optimiser](optimiser.md#ensembles).
- **Epoch**: one pass over the whole training set. See [optimiser](optimiser.md#batch-size-and-epochs).
- **Euler method** (also: Euler step): the ODE solver $x_{k+1} = x_k + h\,v(x_k, t_k)$, which moves for a time $h$, the step size, at the velocity found at the current point; for tokens, the same rule turns jump rates into jump probabilities $h\,u_t(b \mid a)$. See [differentiable](differentiable.md#simulators-and-the-euler-method).
- **Event detection**: solving for the time within a simulation step at which an event such as a bounce happens, and applying it there. See [differentiable](differentiable.md#bounces-and-the-coefficient-of-restitution).
- **Exchangeability**: the property of a set of examples whose joint distribution does not change when they are reordered, as for independent draws from one distribution; the assumption of conformal prediction. See [optimiser](optimiser.md#conformal-prediction).
- **Explicit representation** (also: explicit primitives): a representation whose parameters are the primitives themselves, such as a list of 2D Gaussians. See [differentiable](differentiable.md#differentiable-rendering-with-2d-gaussians).

## F

- **Feature inversion**: optimising an input whose activations at a layer match given ones. See [gradients](gradients.md#names-you-will-meet).
- **Federated learning**: training across many clients that keep their data and send the server updates computed on it, which the server averages. See [gradients](gradients.md#gradient-inversion-in-federated-learning).
- **FGSM** (also: fast gradient sign method): the one-step attack $x' = \operatorname{clip}_{[0,1]}(x + \varepsilon \operatorname{sign}(\nabla_x L))$. See [gradients](gradients.md#fgsm-and-pgd).
- **Filtered back-projection**: the classical way to invert the Radon transform in computed tomography, which needs many angles. See [differentiable](differentiable.md#computed-tomography-and-the-radon-transform).
- **Finite difference**: an estimate of a derivative from evaluations of the function, such as the central difference $(f(\theta + h) - f(\theta - h)) / 2h$. See [differentiable](differentiable.md#finite-differences-and-automatic-differentiation).
- **Forward problem**: computing the effects from the causes, such as where a ball with given launch velocity lands. See [differentiable](differentiable.md#inverse-problems).
- **Forward-mode differentiation**: automatic differentiation that propagates a derivative alongside the computation (`torch.func.jvp`), cheap in memory and suited to a single input parameter. See [differentiable](differentiable.md#backpropagation-through-an-unrolled-simulation).
- **Fourier features** (also: random Fourier features; Fourier feature mapping): an encoding $\gamma(p) = [\sin(b_j^\top p), \cos(b_j^\top p)]_j$ of an input coordinate, with frequencies $b_j$ drawn at random once and then fixed. SAM encodes clicked points with them (Segment Anything supplement, §2.3). See [differentiable](differentiable.md#spectral-bias-and-fourier-features).
- **Fourier neural operator**: a network that maps a function to a function, for example an initial condition to the solution of a PDE. See [differentiable](differentiable.md#names-you-will-meet).
- **Full-batch gradient descent**: gradient descent that uses the whole training set at every step. See [optimiser](optimiser.md#gradient-descent-and-underdetermined-problems).

## G

- **Gaussian splatting** (also: 3D Gaussian splatting): a scene stored as many 3D Gaussians, projected to the image, blended by alpha compositing and fitted to photographs by gradient descent, with Gaussians added and removed during fitting (adaptive density control). See [differentiable](differentiable.md#gaussian-splatting-and-radiance-fields).
- **Grad-CAM**: a coarse saliency map built from the gradients of a class score with respect to the last convolutional layer (Selvaraju et al., 2017). See [gradients](gradients.md#names-you-will-meet).
- **Gradient checking**: comparing a gradient computed by automatic differentiation with a finite difference. See [differentiable](differentiable.md#finite-differences-and-automatic-differentiation).
- **Gradient descent**: updating the weights by $w_{k+1} = w_k - \eta\,\nabla L(w_k)$ from an initialisation $w_0$. See [optimiser](optimiser.md#gradient-descent-and-underdetermined-problems).
- **Gradient inversion** (also: gradient leakage): recovering a client's data from the gradient it shares, by analytic recovery, reading the data off a layer's gradient, or by optimisation, as in DLG. See [gradients](gradients.md#gradient-inversion-in-federated-learning).
- **Grid of free values** (also: pixel grid): a representation of an unknown function by one parameter per grid point, read between the points by bilinear interpolation. See [differentiable](differentiable.md#representations-of-an-unknown-function).
- **Grokking**: the name Power et al. (2022) gave to a pattern of training and test accuracy over long training runs on small algorithmic tasks. See [optimiser](optimiser.md#grokking).

## H

- **Harmonics**: the sine waves at integer multiples of a note's fundamental frequency $f_0$ (the pitch), each with its own amplitude and phase offset $\phi_k$; the pattern of amplitudes over the harmonics and over time mostly sets the timbre. See [differentiable](differentiable.md#harmonics-amplitudes-and-phases).
- **Hessian**: the symmetric matrix $H_{ij} = \partial^2 L / \partial w_i \partial w_j$ of second derivatives of the loss. See [optimiser](optimiser.md#curvature-hessian-and-sharpness).
- **Hessian-vector product**: the product $Hv$, computed as the gradient of $\nabla L^\top v$ without forming $H$. See [gradients](gradients.md#higher-order-gradients-and-double-backpropagation).
- **Higher-order derivatives**: derivatives of a gradient, obtained by differentiating through the computation that produced it. See [gradients](gradients.md#higher-order-gradients-and-double-backpropagation).
- **Honest-but-curious server**: in federated learning, a server that only observes the shared gradients, as opposed to a malicious server that also chooses the weights it sends. See [gradients](gradients.md#gradient-inversion-in-federated-learning).
- **Hypernetwork**: a network whose output is the weights of another network. See [gradients](gradients.md#names-you-will-meet).

## I

- **iDLG**: DLG with the label first read off the last layer's gradient. See [gradients](gradients.md#names-you-will-meet).
- **Ill-posed problem**: a problem that is not well-posed, that is, whose solution fails to exist, to be unique or to depend continuously on the data. See [differentiable](differentiable.md#ill-posed-problems-and-regularisation).
- **Implicit bias** (also: implicit regularisation): the preference of an optimiser among solutions that minimise the loss equally, which no term of the loss expresses, as opposed to the explicit bias of a regulariser. See [optimiser](optimiser.md#implicit-bias-of-gradient-descent).
- **Influence functions**: estimating the effect of one training example on a prediction. See [gradients](gradients.md#per-example-gradients-as-data).
- **Input gradient**: the gradient $\nabla_x L$ of the loss with respect to the input, with one entry per pixel. See [gradients](gradients.md#gradients-with-respect-to-the-input).
- **Input-gradient regularisation**: adding $\lambda$ times the squared norm of the input gradient to the training loss. See [gradients](gradients.md#input-gradient-regularisation-and-double-backpropagation).
- **Integrated gradients**: the input gradient averaged along a straight path from a baseline image to the input, multiplied by the difference between them (Sundararajan et al., 2017). See [gradients](gradients.md#names-you-will-meet).
- **Interpolation threshold**: the model size at which a model can just fit its training points; for random features, as many features as points. The peak of double descent sits there. See [optimiser](optimiser.md#double-descent-and-random-features).
- **Interval bound propagation** (also: IBP): pushing a box of allowed inputs through a network, layer by layer, to a box that contains every reachable output, in order to certify predictions. See [gradients](gradients.md#certified-robustness-and-interval-bound-propagation).
- **Inverse problem** (also: analysis by synthesis): finding the parameters that produced an observation, usually by minimising the mismatch $\lVert F(\theta) - y_{\text{obs}} \rVert^2$ through a forward model $F$. See [differentiable](differentiable.md#inverse-problems).

## J

- **Jacobian** (also: product of Jacobians): the matrix of partial derivatives of one step's outputs with respect to its inputs; the derivative of an unrolled simulation is a product of one Jacobian per step. See [differentiable](differentiable.md#backpropagation-through-an-unrolled-simulation), [differentiable](differentiable.md#products-of-jacobians).

## K

- **KAN** (also: Kolmogorov-Arnold network; KANLayer): a network that puts a learned one-variable curve on every connection, after the Kolmogorov-Arnold representation theorem. See [differentiable](differentiable.md#names-you-will-meet).

## L

- **L2 penalty**: the term $\frac{\lambda}{2}\lVert w \rVert^2$ added to the loss, whose gradient $\lambda w$ passes through the optimiser with the loss gradient. See [optimiser](optimiser.md#regularisation-ridge-and-weight-decay).
- **Laplace approximation**: a Gaussian approximation of the posterior of the weights, centred at the trained weights, with the inverse Hessian of the regularised loss as covariance. See [optimiser](optimiser.md#laplace-approximation).
- **Leaf**: a tensor that a computation starts from and that is marked as needing a gradient (`requires_grad=True`). See [gradients](gradients.md#automatic-differentiation-in-reverse-mode).
- **Learning rate** (also: lr): the factor $\eta$ that scales each step of gradient descent, set by the `--lr` option. See [optimiser](optimiser.md#gradient-descent-and-underdetermined-problems).
- **Linear scaling rule**: making the learning rate proportional to the batch size. See [optimiser](optimiser.md#names-you-will-meet).
- **Loss landscape**: the loss as a function of the parameters, often looked at along a one-dimensional slice. See [differentiable](differentiable.md#non-convex-losses-and-multiple-initialisations).
- **Lp norm**: a norm that measures the size of a perturbation, such as $\lVert \delta \rVert_\infty = \max_i \lvert \delta_i \rvert$ or $\lVert \delta \rVert_2$. See [gradients](gradients.md#adversarial-examples-and-threat-models).

## M

- **MC dropout**: keeping dropout on at test time and averaging predictions over several passes. See [optimiser](optimiser.md#names-you-will-meet).
- **Mini-batch** (also: batch): a few examples drawn from the training set for one update. See [optimiser](optimiser.md#batch-size-and-epochs).
- **Minimum-norm solution**: the solution of smallest L2 norm of an underdetermined system $Aw = b$, equal to $A^{+} b$. See [optimiser](optimiser.md#minimum-norm-solution).
- **Momentum** (also: heavy ball): an optimiser that steps along a running sum of past gradients, $v_k = \beta v_{k-1} + g_k$, $w_k = w_{k-1} - \eta v_k$. See [optimiser](optimiser.md#momentum-adam-and-sign-descent).
- **Momentum (lecture 5 form)**: $u_t = \gamma u_{t-1} + \eta g_t$, $w_{t+1} = w_t - u_t$, with the learning rate inside the buffer; the labs write $v_k = \beta v_{k-1} + g_k$, $w_k = w_{k-1} - \eta v_k$. The two agree while $\eta$ is fixed. See [optimiser](optimiser.md#in-the-lectures).
- **Multi-objective problem**: minimising several objectives at once, usually through a weighted sum $\sum_i \alpha_i f_i(w)$ with positive weights (scalarisation). See [optimiser](optimiser.md#several-objectives-and-the-pareto-front).
- **Multiple shooting**: splitting a long trajectory into short pieces whose initial states are fitted too, with penalties that join them up. See [differentiable](differentiable.md#chaos-and-sensitivity-to-initial-conditions).
- **Multi-start optimisation** (also: random restarts): running gradient descent from many initialisations and keeping the best result. See [differentiable](differentiable.md#non-convex-losses-and-multiple-initialisations).

## N

- **NeRF** (also: neural radiance field): a coordinate network from 3D position and viewing direction to colour and density, whose pixels are rendered by volume rendering, accumulating colour weighted by density along the camera ray, and which is fitted to photographs. See [differentiable](differentiable.md#gaussian-splatting-and-radiance-fields).
- **Neural ODE**: a network that defines the derivative of a state, integrated by an ODE solver and trained through it. See [differentiable](differentiable.md#names-you-will-meet).
- **Null space**: the set of vectors $u$ with $Au = 0$, which can be added to a solution of $Aw = b$ without changing the fit. See [optimiser](optimiser.md#gradient-descent-and-underdetermined-problems), [differentiable](differentiable.md#ill-posed-problems-and-regularisation).

## O

- **Over-parameterised**: said of a model with more weights than training examples, which can fit the training set in many ways. See [optimiser](optimiser.md#gradient-descent-and-underdetermined-problems).

## P

- **Pareto front**: the objective values of the Pareto-optimal points, where a point is Pareto optimal if no other point is at least as good on every objective and strictly better on one; these points form the Pareto set. See [optimiser](optimiser.md#several-objectives-and-the-pareto-front).
- **PCGrad**: a multi-task method that, when two task gradients conflict, projects each onto the plane perpendicular to the other. See [optimiser](optimiser.md#several-objectives-and-the-pareto-front).
- **Per-example gradient**: the gradient of the loss of one training example with respect to the weights. See [gradients](gradients.md#per-example-gradients-as-data).
- **Perturbation budget** (also: epsilon): the radius $\varepsilon$ of the ball of allowed changes in a threat model. See [gradients](gradients.md#adversarial-examples-and-threat-models).
- **PGD** (also: projected gradient descent; basic iterative method): an attack that takes several signed gradient steps on the input, each followed by projection back onto the allowed set. See [gradients](gradients.md#fgsm-and-pgd).
- **PINN** (also: physics-informed neural network): a network trained to satisfy a differential equation, through a residual term evaluated at collocation points, and its initial conditions. See [differentiable](differentiable.md#physics-informed-neural-networks).
- **Plenoxels**: a radiance field stored as a sparse voxel grid with a total-variation regulariser, without a network. See [differentiable](differentiable.md#names-you-will-meet).
- **Power iteration**: finding the largest eigenvalue of a matrix by multiplying a vector by it again and again; with Hessian-vector products it gives the sharpness. See [optimiser](optimiser.md#curvature-hessian-and-sharpness), [gradients](gradients.md#higher-order-gradients-and-double-backpropagation).
- **Prior**: a preference among hypotheses held before the data is seen; the course also uses the word loosely for the functions a parameterisation and its training reach easily, and calls an image prior a regulariser that favours natural-looking images. See [differentiable](differentiable.md#ill-posed-problems-and-regularisation), [gradients](gradients.md#activation-maximisation).
- **Pseudoinverse** (also: Moore-Penrose inverse): the matrix $A^{+}$ for which $A^{+} b$ is the least-squares solution of smallest norm. See [optimiser](optimiser.md#minimum-norm-solution).
- **PSNR** (also: peak signal-to-noise ratio): the picture quality $10 \log_{10}(1 / \mathrm{MSE})$ in decibels for pixel values in $[0, 1]$; higher is better. See [gradients](gradients.md#psnr), [differentiable](differentiable.md#psnr).

## R

- **Radon transform**: the map from a function to all its projections, the line integrals $p_\theta(s)$ along parallel rays in each direction; arranged as an image over $\theta$ and $s$ they form the sinogram. See [differentiable](differentiable.md#computed-tomography-and-the-radon-transform).
- **Random features**: a linear model on fixed, randomly chosen nonlinear features, of which only the output weights are fitted. See [optimiser](optimiser.md#double-descent-and-random-features).
- **Rank correlation** (also: Spearman correlation): the correlation between two rankings, used to compare saliency maps. See [gradients](gradients.md#saliency-maps-and-their-sanity-checks).
- **Regulariser** (also: regularisation): a term added to the loss, or a change to the update, that favours some solutions over others independently of the data. See [optimiser](optimiser.md#regularisation-ridge-and-weight-decay), [differentiable](differentiable.md#ill-posed-problems-and-regularisation).
- **ReLU**: the activation $\max(0, u)$. See [differentiable](differentiable.md#differentiable-almost-everywhere).
- **Reparameterisation**: storing a constrained parameter through an unconstrained one, such as $\log \sigma$ for a positive width. See [differentiable](differentiable.md#differentiable-rendering-with-2d-gaussians).
- **Ridge regression**: least squares with an L2 penalty, $\min_w \lVert F w - y \rVert^2 + \lambda \lVert w \rVert^2$. See [optimiser](optimiser.md#regularisation-ridge-and-weight-decay).
- **Robust accuracy**: the fraction of test examples classified correctly under every change allowed by the threat model. See [gradients](gradients.md#adversarial-examples-and-threat-models).
- **Runge-Kutta method**: an ODE solver that evaluates the field more than once per step, with a smaller error than Euler for the same step size; Heun's method is the simplest of this kind. See [differentiable](differentiable.md#simulators-and-the-euler-method).

## S

- **Saliency map**: an image of how sensitive a class logit is to each pixel, in its simplest form the absolute input gradient; gradient times input multiplies it by the pixel value. See [gradients](gradients.md#saliency-maps-and-their-sanity-checks).
- **SAM** (also: sharpness-aware minimisation; in the lecture 7 supplement SAM is the Segment Anything model): an update that takes the gradient at the worst point in a small ball around the weights. See [optimiser](optimiser.md#sharpness-aware-minimisation).
- **Sanity checks for saliency maps**: tests of whether a saliency map changes when the model or the data change: the model randomisation test replaces the trained weights by random ones, and the data randomisation test trains on randomly permuted labels. See [gradients](gradients.md#saliency-maps-and-their-sanity-checks).
- **Score (conformal prediction)**: a function $s(x, y)$ that is large when $y$ is a poor answer for $x$, from which conformal prediction builds its sets. See [optimiser](optimiser.md#conformal-prediction).
- **Semi-implicit Euler** (also: symplectic Euler): the Euler variant that updates the velocity first and then moves the position with the new velocity. See [differentiable](differentiable.md#simulators-and-the-euler-method).
- **SGD** (also: stochastic gradient descent): gradient descent with the gradient estimated on a mini-batch. See [optimiser](optimiser.md#batch-size-and-epochs).
- **Sharpness**: the largest eigenvalue $\lambda_{\max}(H)$ of the Hessian of the loss. See [optimiser](optimiser.md#curvature-hessian-and-sharpness).
- **Sign descent** (also: signSGD): an optimiser that steps along the sign of each coordinate of the gradient. See [optimiser](optimiser.md#momentum-adam-and-sign-descent).
- **SiLU**: the activation $u / (1 + e^{-u})$, the input times its sigmoid. See [differentiable](differentiable.md#physics-informed-neural-networks).
- **SmoothGrad**: a saliency map averaged over noisy copies of the input (Smilkov et al., 2017). See [gradients](gradients.md#saliency-maps-and-their-sanity-checks).
- **Soft edge**: a pen-stroke edge drawn with a sigmoid of the distance to the stroke, $\operatorname{sigmoid}((r - d) / s)$, which becomes a step as the softness $s$ goes to 0. See [differentiable](differentiable.md#continuation-and-annealing).
- **Softplus**: the positive, differentiable function $\log(1 + e^z)$. See [differentiable](differentiable.md#representations-of-an-unknown-function).
- **Spectral bias**: a systematic dependence of the speed at which gradient descent fits a frequency component of the target on its frequency. See [differentiable](differentiable.md#spectral-bias-and-fourier-features).
- **Spectrogram**: the magnitude of the short-time Fourier transform of a sound, which measures the energy at each frequency in short windows and discards the phase; the waveform distance instead compares two sounds sample by sample. See [differentiable](differentiable.md#harmonics-amplitudes-and-phases).
- **Stability limit**: the largest sharpness at which gradient descent with a given learning rate is still stable on a quadratic, called the limit in the handout. See [optimiser](optimiser.md#stability-of-gradient-descent), [optimiser](optimiser.md#edge-of-stability).
- **Step size** (lecture 5 usage): the lectures\' second name for the learning rate $\eta$; this course says learning rate, and keeps "step size" for the step of a numerical method (Euler, Langevin). See [optimiser](optimiser.md#in-the-lectures).
- **Straight-through estimator**: treating a rounding or a step as the identity in the backward pass. See [gradients](gradients.md#names-you-will-meet).
- **Surrogate gradient**: a smooth stand-in for the derivative of a spike in the backward pass. See [gradients](gradients.md#names-you-will-meet).

## T

- **Threat model**: the set of changes an attacker may make, or the abilities an attacker is assumed to have. See [gradients](gradients.md#adversarial-examples-and-threat-models), [gradients](gradients.md#gradient-inversion-in-federated-learning).
- **Total variation**: a penalty on the absolute differences between neighbouring pixels. See [gradients](gradients.md#activation-maximisation), [differentiable](differentiable.md#ill-posed-problems-and-regularisation).
- **Transferability**: adversarial examples made on one network often fool another trained on the same task. See [gradients](gradients.md#names-you-will-meet).

## U

- **Underdetermined problem** (also: underdetermined): a system with fewer independent equations than unknowns, which has infinitely many exact solutions. See [optimiser](optimiser.md#gradient-descent-and-underdetermined-problems).
- **Update** (also: step; iteration): one change of the parameters, computed from one gradient estimate. See [optimiser](optimiser.md#batch-size-and-epochs).

## W

- **Weight decay**: shrinking the weights by a fixed fraction at every update, in addition to the optimiser's step. Lecture 5 uses the name for an L2 penalty, which gives the same update only for plain gradient descent. See [optimiser](optimiser.md#regularisation-ridge-and-weight-decay).
