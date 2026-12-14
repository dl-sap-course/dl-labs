# Glossary

This glossary lists the terms of the course, one line each. Each line gives the plain words or abbreviations the handouts use next to the standard term, a one-sentence definition, and links to the sections of the theory notes that explain the term. The notes give the full definitions, formulas and context.

## A

- **Activation maximisation** (also: feature visualisation): changing the input by gradient ascent, with the weights fixed, so that a chosen output of the network becomes large, usually with an image prior as a regulariser. See [gradients](gradients.md#activation-maximisation).
- **Adam**: an optimiser that keeps running averages of the gradient and of its elementwise square and steps along the first divided by the square root of the second, coordinate by coordinate, after a bias correction that undoes the pull of the zero starting values. See [optimiser](optimiser.md#momentum-adam-and-sign-descent), [build](build.md#the-training-loop).
- **AdamW** (also: decoupled weight decay): Adam with weight decay applied outside the adaptive step, $w_k = w_{k-1} - \eta\,(\hat m_k / (\sqrt{\hat s_k} + \epsilon) + \lambda w_{k-1})$. See [optimiser](optimiser.md#regularisation-ridge-and-weight-decay).
- **Adaptive prediction sets** (also: APS): conformal prediction sets for classification that add classes from the most probable down until their total probability passes a threshold. See [optimiser](optimiser.md#conformal-prediction).
- **Addition modulo P**: a classification task whose input is a pair $(a, b)$ of numbers below $P$ and whose label is $(a + b) \bmod P$. See [optimiser](optimiser.md#grokking).
- **Adjacency matrix**: the $n \times n$ matrix with $A_{uv} = 1$ if nodes $u$ and $v$ are joined by an edge and 0 otherwise; symmetric for an undirected graph. See [structure](structure.md#adjacency-and-degree).
- **Adjoint method**: a way to compute the gradient of a simulation by solving a second equation backwards in time, without storing every step. See [differentiable](differentiable.md#names-you-will-meet).
- **Adversarial example**: an input $x + \delta$, with $\delta$ inside the threat model, that the model gets wrong although it gets $x$ right. See [gradients](gradients.md#adversarial-examples-and-threat-models).
- **Adversarial training**: training on adversarial examples, usually found by PGD, in place of clean ones. See [gradients](gradients.md#fgsm-and-pgd).
- **Aggregation**: the part of a message-passing layer that combines any number of messages into one vector, such as their sum, mean or maximum. See [structure](structure.md#message-passing), [structure](structure.md#aggregation-and-expressivity).
- **Alpha compositing**: blending colours from front to back, $C = \sum_i c_i \alpha_i \prod_{j<i}(1 - \alpha_j)$, so that nearer objects hide farther ones. See [differentiable](differentiable.md#gaussian-splatting-and-radiance-fields).
- **Annealing**: continuation in which a smoothing or noise parameter is lowered step by step, as in a soft edge that is sharpened during fitting or noise levels that decrease during sampling. See [differentiable](differentiable.md#continuation-and-annealing).
- **Approximation**: the question whether some setting of the parameters makes the model compute the target function or something close to it, which depends only on the architecture and its size. See [inductive_bias](inductive_bias.md#approximation-optimisation-and-generalisation).
- **Automatic differentiation** (also: autograd; reverse-mode automatic differentiation): computing exact derivatives of a program by applying the chain rule to the operations it executes; in reverse mode, one backward pass gives the gradient of a scalar with respect to every leaf. See [gradients](gradients.md#automatic-differentiation-in-reverse-mode), [differentiable](differentiable.md#finite-differences-and-automatic-differentiation).

## B

- **Backpropagation** (also: backward pass): reverse-mode automatic differentiation of the loss, which computes its gradient with respect to the parameters (`loss.backward()`). See [build](build.md#the-training-loop), [gradients](gradients.md#automatic-differentiation-in-reverse-mode).
- **Backpropagation through time**: reverse-mode differentiation of a recurrence or simulation unrolled into one computation graph with a copy of the step per time step, evaluated one step at a time backwards; its memory grows with the number of steps; lecture 12.1 introduces it for recurrent networks. See [differentiable](differentiable.md#backpropagation-through-an-unrolled-simulation).
- **Bandwidth** (also: scale): the standard deviation $s$ of the random frequencies of a Fourier feature encoding, which sets the typical frequency of the features. See [parameterisation](parameterisation.md#fourier-features).
- **Basin of attraction**: the set of starting points from which gradient descent ends in a given minimum. See [differentiable](differentiable.md#non-convex-losses-and-multiple-initialisations).
- **Batch normalisation**: a layer that rescales each coordinate of its input to mean 0 and standard deviation 1 over the batch, then applies a learned scale and shift; in evaluation mode it uses stored statistics. See [build](build.md#the-training-loop).
- **Batch size**: the number $B$ of examples in a mini-batch. See [build](build.md#the-training-loop), [optimiser](optimiser.md#batch-size-and-epochs).
- **Bayesian neural network**: a network whose weights are treated as random, with a prior, and whose predictions average over the posterior given the training data. See [optimiser](optimiser.md#laplace-approximation).
- **Bézier curve** (also: quadratic Bézier curve): the curve $B(t) = (1-t)^2 P_0 + 2t(1-t) P_1 + t^2 P_2$, which runs from $P_0$ to $P_2$ and is pulled towards the control point $P_1$. See [differentiable](differentiable.md#continuation-and-annealing).
- **Brax**: a differentiable rigid-body physics engine for robotics, written in JAX. See [differentiable](differentiable.md#names-you-will-meet).

## C

- **Certified accuracy**: the fraction of test inputs that are both classified correctly and certified at budget $\varepsilon$, a certificate being a proof that no change in the threat model alters the prediction; it is a lower bound on the robust accuracy. See [gradients](gradients.md#certified-robustness-and-interval-bound-propagation).
- **Chance level**: the loss or accuracy of a model that gives every class the same probability $1/K$; the chance-level accuracy is $1/K$ when the classes are balanced. See [build](build.md#chance-level).
- **Chaos** (also: chaotic system; sensitive dependence on initial conditions): the behaviour of a deterministic system whose trajectories, started arbitrarily close together, separate quickly and soon become unrelated. See [differentiable](differentiable.md#chaos-and-sensitivity-to-initial-conditions).
- **Circular padding**: padding with the values from the opposite side of the input, as if the image were wrapped around a torus (`padding_mode="circular"`). See [inductive_bias](inductive_bias.md#padding).
- **Circular shift**: the shift $(S_t x)[i] = x[(i - t) \bmod N]$, in which the values that leave one end come back at the other. See [inductive_bias](inductive_bias.md#equivariance-and-invariance).
- **Coefficient of restitution** (also: bounce): the factor $e \in [0, 1]$ by which a bounce reverses the vertical velocity, $v_y^+ = -e\,v_y^-$. See [differentiable](differentiable.md#bounces-and-the-coefficient-of-restitution).
- **Computational graph** (also: computation graph): the record of the operations that produced a value, which reverse-mode automatic differentiation walks backwards. See [gradients](gradients.md#automatic-differentiation-in-reverse-mode), [differentiable](differentiable.md#differentiable-programming).
- **Computed tomography** (also: CT): reconstructing a cross-section of a body from X-ray projections taken from many directions. See [differentiable](differentiable.md#computed-tomography-and-the-radon-transform).
- **Conflicting gradients** (also: conflict): two objectives conflict on shared weights when their gradients point in opposing directions, $g_1^\top g_2 < 0$. See [optimiser](optimiser.md#several-objectives-and-the-pareto-front).
- **Conformal prediction**: a method that turns the predictions of any trained model into prediction sets that contain the true answer with a chosen probability $1 - \alpha$, assuming only exchangeability; split conformal prediction takes its threshold from the scores of a separate calibration split. See [optimiser](optimiser.md#conformal-prediction).
- **Continuation**: solving an optimisation problem through a sequence of related problems that move from an easier version to the one wanted, each started from the previous solution. See [differentiable](differentiable.md#continuation-and-annealing).
- **Contraction**: a map with $\lVert F(a) - F(b) \rVert \le c \lVert a - b \rVert$ for some $c < 1$; iterating it converges to a unique fixed point from any start. See [parameterisation](parameterisation.md#fixed-points).
- **Convex**: a loss is convex if the segment between any two points of its graph lies on or above the graph, so that it has no local minima other than the global one. See [differentiable](differentiable.md#non-convex-losses-and-multiple-initialisations).
- **ConViT**: a Vision Transformer whose attention can start out local, like a convolution. See [inductive_bias](inductive_bias.md#names-you-will-meet).
- **Convolutional layer** (also: convolution; cross-correlation): a layer that applies the same small filter at every position of its input; deep learning libraries compute a cross-correlation and call it a convolution. See [inductive_bias](inductive_bias.md#convolution).
- **Coordinate network** (also: implicit neural representation; INR; neural field): a network that takes a coordinate as input and returns the value of one signal there, so that its weights store that signal; the lab's plain network receives the raw coordinate. See [parameterisation](parameterisation.md#coordinate-networks), [differentiable](differentiable.md#representations-of-an-unknown-function).
- **Coverage** (also: hit rate): the fraction of prediction sets that contain the true answer. See [optimiser](optimiser.md#conformal-prediction).
- **Critical batch size**: roughly the batch size below which a larger batch cuts the number of updates almost in proportion, and above which extra examples are mostly wasted (McCandlish et al., 2018). See [optimiser](optimiser.md#batch-size-and-epochs).
- **Cross-entropy loss** (also: cross-entropy): the loss $\ell = -\log p_y = -z_y + \log \sum_j e^{z_j}$ of an example with correct class $y$, the negative log-likelihood of the label. See [build](build.md#logits-softmax-and-cross-entropy), [gradients](gradients.md#gradient-of-the-cross-entropy-with-respect-to-the-logits).
- **Curriculum**: training on easy examples first and harder ones later, a form of continuation. See [differentiable](differentiable.md#continuation-and-annealing).
- **Curvature**: the second derivative of a function; for a loss of many weights, the curvature in the direction of a unit vector $u$ is $u^\top H u$. See [optimiser](optimiser.md#curvature-hessian-and-sharpness).
- **Cycle** (also: ring): a set of $k$ nodes joined in a loop; a triangle is a cycle of three. See [structure](structure.md#graphs).
- **Cyclic group** (also: C4): the group $\{I, R, R^2, R^3\}$ of rotations by multiples of 90 degrees, written $C_4$. See [structure](structure.md#invariance-and-equivariance).

## D

- **Data attribution**: estimating how much a training example pushed a prediction, by comparing the gradient of that example with the gradient of the prediction. See [gradients](gradients.md#per-example-gradients-as-data).
- **Data augmentation** (also: augmentation): training on transformed copies of the examples, such as shifts, crops or rotations, with the same labels. See [inductive_bias](inductive_bias.md#data-augmentation), [structure](structure.md#data-augmentation).
- **Data leakage**: any path by which information about the test data, or about the labels to be predicted, reaches the model or the choices made during training. See [build](build.md#training-validation-and-test-splits).
- **DDSP** (also: differentiable digital signal processing): keeping a classical synthesiser inside a differentiable program and learning only its controls, with a loss that compares spectrograms. See [differentiable](differentiable.md#harmonics-amplitudes-and-phases).
- **Deep ensemble**: an ensemble of copies of the same network trained from different random initialisations and data orders, with averaged predictions. See [optimiser](optimiser.md#ensembles).
- **Deep equilibrium model**: a network whose output is the fixed point $h^* = F_\theta(h^*, x)$ of one block, found by root finding and trained by implicit differentiation. See [parameterisation](parameterisation.md#fixed-points).
- **Deep image prior**: restoring one corrupted image by fitting a randomly initialised convolutional network, fed a fixed random input, to that image alone. See [parameterisation](parameterisation.md#deep-image-prior-and-early-stopping).
- **Deep Leakage from Gradients** (also: DLG): gradient inversion by optimisation-based recovery: guessed inputs, and labels if unknown, are adjusted until the gradient they produce matches the shared gradient. See [gradients](gradients.md#gradient-inversion-in-federated-learning).
- **Deep Sets** (also: SumOverElements): the permutation-invariant architecture $f(\{x_1, \dots, x_m\}) = \rho(\sum_i \varphi(x_i))$ for functions of sets. See [inductive_bias](inductive_bias.md#permutation-invariance-and-deep-sets), [structure](structure.md#deep-sets).
- **Deep thinking networks**: looped networks that are run for more iterations to solve harder instances of a problem (Schwarzschild et al., 2021; Bansal et al., 2022). See [parameterisation](parameterisation.md#names-you-will-meet), [parameterisation](parameterisation.md#weight-tying-and-looped-networks).
- **DeepONet**: a neural operator built from one network for the input function and one for the query point. See [differentiable](differentiable.md#names-you-will-meet).
- **DeepSDF**: a network that represents shapes by their signed distance functions. See [parameterisation](parameterisation.md#signed-distance-functions).
- **Degree**: the number of neighbours $d_v$ of a node; the degree matrix $D$ is the diagonal matrix with $D_{vv} = d_v$. See [structure](structure.md#adjacency-and-degree).
- **Differentiable almost everywhere**: having a derivative everywhere except on a set of measure zero, as ReLU and branches such as `torch.where` do. See [differentiable](differentiable.md#differentiable-almost-everywhere).
- **Differentiable programming**: writing whole programs, networks or not, out of differentiable operations, so that gradient descent can adjust any number that goes into them. See [differentiable](differentiable.md#differentiable-programming).
- **Differentiable renderer** (also: renderer): a renderer, which turns a scene representation into an image, that also gives the derivative of every pixel with respect to the scene's parameters. See [differentiable](differentiable.md#differentiable-rendering-with-2d-gaussians).
- **Differentiable vector graphics**: a differentiable rasteriser for curves and shapes, used to fit vector drawings to images (Li et al., 2020). See [differentiable](differentiable.md#names-you-will-meet).
- **DiffTaichi**: a programming language for differentiable physical simulation. See [differentiable](differentiable.md#names-you-will-meet), [differentiable](differentiable.md#bounces-and-the-coefficient-of-restitution).
- **Double backpropagation**: differentiating, with respect to the weights, a quantity that itself contains a gradient, such as a penalty on the input gradient. See [gradients](gradients.md#higher-order-gradients-and-double-backpropagation), [parameterisation](parameterisation.md#the-eikonal-equation).
- **Double descent**: the name Belkin et al. (2019) gave to a particular shape of the test-error curve plotted against model size. See [optimiser](optimiser.md#double-descent-and-random-features).
- **Down-sampling**: reducing the resolution of a feature map, by pooling or by a stride above 1. See [inductive_bias](inductive_bias.md#pooling-and-global-pooling).
- **Dropout**: a layer that sets random units to zero during training only. See [build](build.md#names-you-will-meet).

## E

- **Early stopping**: ending training once the held-out loss has not improved for a given number of evaluations, the patience, and keeping the parameters with the lowest held-out loss. See [build](build.md#early-stopping), [parameterisation](parameterisation.md#deep-image-prior-and-early-stopping).
- **Edge of stability**: a regime of full-batch gradient descent, named by Cohen et al. (2021), described by how the sharpness behaves relative to the stability limit of the learning rate during training. See [optimiser](optimiser.md#edge-of-stability).
- **Edges** (also: edge; link): the pairs of nodes joined in a graph, written $\{u, v\}$ for an undirected graph. See [structure](structure.md#graphs).
- **Eikonal equation**: the equation $\lVert \nabla d(p) \rVert = 1$, satisfied by a signed distance function wherever it is differentiable. See [parameterisation](parameterisation.md#the-eikonal-equation).
- **Eikonal regulariser** (also: implicit geometric regularisation): a penalty $\mathbb E_p[(\lVert \nabla_p f_\theta(p) \rVert - 1)^2]$ added to the loss of a network that should be a distance function. See [parameterisation](parameterisation.md#the-eikonal-equation).
- **E(n)-equivariant graph network**: a graph network that passes messages between points in space using only distances, and updates the positions so that they rotate with the input. See [structure](structure.md#equivariant-networks).
- **Ensemble**: several trained models, its members, whose predictions are combined, usually by averaging; their disagreement, the standard deviation of their predictions, is used as a measure of uncertainty. See [optimiser](optimiser.md#ensembles).
- **Epoch**: one pass over the whole training set. See [build](build.md#the-training-loop), [optimiser](optimiser.md#batch-size-and-epochs).
- **Equivariance**: a function $f$ is equivariant to a transformation if transforming the input transforms the output in a corresponding way, $f(g \cdot x) = g \cdot f(x)$. See [inductive_bias](inductive_bias.md#equivariance-and-invariance), [structure](structure.md#invariance-and-equivariance).
- **Equivariant network**: a network in which every layer is equivariant to a group, so that intermediate features also transform predictably. See [structure](structure.md#equivariant-networks).
- **Euler method** (also: Euler step): the ODE solver $x_{k+1} = x_k + h\,v(x_k, t_k)$, which moves for a time $h$, the step size, at the velocity found at the current point; for tokens, the same rule turns jump rates into jump probabilities $h\,u_t(b \mid a)$. See [differentiable](differentiable.md#simulators-and-the-euler-method).
- **Evaluation mode**: the mode set by `model.eval()`, in which dropout is off and batch normalisation uses its stored statistics. See [build](build.md#the-training-loop).
- **Event detection**: solving for the time within a simulation step at which an event such as a bounce happens, and applying it there. See [differentiable](differentiable.md#bounces-and-the-coefficient-of-restitution).
- **Exchangeability**: the property of a set of examples whose joint distribution does not change when they are reordered, as for independent draws from one distribution; the assumption of conformal prediction. See [optimiser](optimiser.md#conformal-prediction).
- **Explicit representation** (also: explicit primitives): a representation whose parameters are the primitives themselves, such as a list of 2D Gaussians. See [differentiable](differentiable.md#differentiable-rendering-with-2d-gaussians).
- **Exploding gradients** (also: exploding; exploding signal): signals and gradients that grow geometrically with depth or with the number of steps. See [structure](structure.md#depth-and-residual-connections).
- **Expressivity** (also: expressive power): the ability of a network to map different graphs, or different neighbourhoods, to different outputs. See [structure](structure.md#aggregation-and-expressivity).
- **Extrapolation**: the prediction of a model outside the region its training inputs cover. See [inductive_bias](inductive_bias.md#activations-with-periodic-structure), [parameterisation](parameterisation.md#coordinate-networks).

## F

- **FAN** (also: Fourier analysis network): a network whose layers output, besides ordinary units, sines and cosines of learned frequencies. See [inductive_bias](inductive_bias.md#activations-with-periodic-structure).
- **Feature inversion**: optimising an input whose activations at a layer match given ones. See [gradients](gradients.md#names-you-will-meet).
- **Feature map** (also: activation map, the lecture 4.4 word): the output of one channel of a convolutional layer, recording how strongly its filter's pattern is present at each position. See [inductive_bias](inductive_bias.md#convolution).
- **Federated learning**: training across many clients that keep their data and send the server updates computed on it, which the server averages. See [gradients](gradients.md#gradient-inversion-in-federated-learning).
- **FGSM** (also: fast gradient sign method): the one-step attack $x' = \operatorname{clip}_{[0,1]}(x + \varepsilon \operatorname{sign}(\nabla_x L))$. See [gradients](gradients.md#fgsm-and-pgd).
- **Filtered back-projection**: the classical way to invert the Radon transform in computed tomography, which needs many angles. See [differentiable](differentiable.md#computed-tomography-and-the-radon-transform).
- **Finite difference**: an estimate of a derivative from evaluations of the function, such as the central difference $(f(\theta + h) - f(\theta - h)) / 2h$. See [differentiable](differentiable.md#finite-differences-and-automatic-differentiation).
- **Fixed point**: a state $h^*$ with $F(h^*) = h^*$, which applying the map again leaves unchanged. See [parameterisation](parameterisation.md#fixed-points).
- **Forward problem**: computing the effects from the causes, such as where a ball with given launch velocity lands. See [differentiable](differentiable.md#inverse-problems).
- **Forward-mode differentiation**: automatic differentiation that propagates a derivative alongside the computation (`torch.func.jvp`), cheap in memory and suited to a single input parameter. See [differentiable](differentiable.md#backpropagation-through-an-unrolled-simulation).
- **Fourier features** (also: random Fourier features; Fourier feature mapping): an encoding $\gamma(p) = [\sin(b_j^\top p), \cos(b_j^\top p)]_j$ of an input coordinate, with frequencies $b_j$ drawn at random once and then fixed. SAM encodes clicked points with them (Segment Anything supplement, §2.3). See [parameterisation](parameterisation.md#fourier-features), [differentiable](differentiable.md#spectral-bias-and-fourier-features).
- **Fourier neural operator**: a network that maps a function to a function, for example an initial condition to the solution of a PDE. See [differentiable](differentiable.md#names-you-will-meet).
- **Fourier series**: a sum of sines and cosines of different frequencies that represents a signal; the frequency of a component is the number of periods it completes per unit of the coordinate. See [parameterisation](parameterisation.md#spectral-bias).
- **Frozen parameter**: a parameter with `requires_grad = False`, which gets no gradient and is not updated. See [build](build.md#the-training-loop).
- **Full-batch gradient descent**: gradient descent that uses the whole training set at every step. See [optimiser](optimiser.md#gradient-descent-and-underdetermined-problems).

## G

- **GAT** (also: graph attention network): a graph network in which each node weighs its neighbours with learned attention weights. See [structure](structure.md#names-you-will-meet).
- **Gaussian splatting** (also: 3D Gaussian splatting): a scene stored as many 3D Gaussians, projected to the image, blended by alpha compositing and fitted to photographs by gradient descent, with Gaussians added and removed during fitting (adaptive density control). See [differentiable](differentiable.md#gaussian-splatting-and-radiance-fields), [parameterisation](parameterisation.md#names-you-will-meet).
- **GCN** (also: graph convolutional network): the averaging message-passing layer with the symmetric normalisation $\tilde D^{-1/2} \tilde A \tilde D^{-1/2}$. See [structure](structure.md#message-passing).
- **G-CNN** (also: group-equivariant CNN): a convolutional network whose layers are equivariant to a chosen group of transformations as well as shifts, in the original form (Cohen and Welling, 2016) quarter turns and reflections, not every rotation. See [structure](structure.md#equivariant-networks), [inductive_bias](inductive_bias.md#names-you-will-meet).
- **Generalisation** (also: generalisation gap): the question whether the parameters found on the training set give low error on new data from the same distribution; the gap between training and test error is the generalisation gap. See [inductive_bias](inductive_bias.md#approximation-optimisation-and-generalisation).
- **Geometric deep learning**: the study of architectures in terms of the symmetries they respect. See [inductive_bias](inductive_bias.md#names-you-will-meet).
- **GIN** (also: Graph Isomorphism Network): a message-passing network with sum aggregation (Xu et al., 2019). See [structure](structure.md#aggregation-and-expressivity), [structure](structure.md#the-weisfeiler-lehman-test).
- **Global pooling**: pooling over the whole feature map, which leaves one number per channel: global max pooling keeps the largest value, $g_c = \max_{i,j} \mathrm{out}_c[i, j]$, and global average pooling the mean. See [inductive_bias](inductive_bias.md#pooling-and-global-pooling).
- **Grad-CAM**: a coarse saliency map built from the gradients of a class score with respect to the last convolutional layer (Selvaraju et al., 2017). See [gradients](gradients.md#names-you-will-meet).
- **Gradient accumulation**: adding the gradients of several batches before one step, to simulate a larger batch. See [build](build.md#the-training-loop).
- **Gradient checking**: comparing a gradient computed by automatic differentiation with a finite difference. See [differentiable](differentiable.md#finite-differences-and-automatic-differentiation).
- **Gradient descent**: updating the weights by $w_{k+1} = w_k - \eta\,\nabla L(w_k)$ from an initialisation $w_0$. See [optimiser](optimiser.md#gradient-descent-and-underdetermined-problems), [build](build.md#the-training-loop).
- **Gradient inversion** (also: gradient leakage): recovering a client's data from the gradient it shares, by analytic recovery, reading the data off a layer's gradient, or by optimisation, as in DLG. See [gradients](gradients.md#gradient-inversion-in-federated-learning).
- **Gradient norm clipping** (also: gradient clipping): rescaling the gradient before an update so that its norm does not exceed a threshold (`torch.nn.utils.clip_grad_norm_`), as in lecture 12.2. See [parameterisation](parameterisation.md#fixed-points).
- **Graph**: a set of nodes (vertices) and a set of edges, each joining two nodes; in an undirected graph an edge $\{u, v\}$ joins both ways, and the neighbours $\mathcal N(v)$ of a node are the nodes joined to it. See [structure](structure.md#graphs).
- **Graph classification**: one prediction for a whole graph, read from a readout that combines all node embeddings, for example their sum. See [structure](structure.md#node-features-and-embeddings).
- **Graph distance** (also: distance): the number of edges on the shortest path between two nodes, where a path is a sequence of nodes in which consecutive ones are neighbours; a graph is connected if every pair of nodes is joined by some path. See [structure](structure.md#graphs).
- **Graph neural network** (also: GNN): a stack of message-passing layers. See [structure](structure.md#message-passing).
- **GraphCast**: a graph network for medium-range weather forecasting on a mesh covering the globe. See [structure](structure.md#names-you-will-meet).
- **Grid of free values** (also: pixel grid): a representation of an unknown function by one parameter per grid point, read between the points by bilinear interpolation. See [differentiable](differentiable.md#representations-of-an-unknown-function).
- **Grokking**: the name Power et al. (2022) gave to a pattern of training and test accuracy over long training runs on small algorithmic tasks. See [optimiser](optimiser.md#grokking).
- **Group** (also: symmetry group): a set of transformations that can be composed, each with an inverse, and containing the identity. See [structure](structure.md#invariance-and-equivariance).
- **Group averaging** (also: symmetrisation): building invariance into a model by averaging a network's outputs over all transformed copies of the input, $f(x) = \frac{1}{|G|} \sum_{h \in G} g_\theta(h \cdot x)$. See [structure](structure.md#group-averaging-and-test-time-augmentation).

## H

- **Harmonics**: the sine waves at integer multiples of a note's fundamental frequency $f_0$ (the pitch), each with its own amplitude and phase offset $\phi_k$; the pattern of amplitudes over the harmonics and over time mostly sets the timbre. See [differentiable](differentiable.md#harmonics-amplitudes-and-phases).
- **Hessian**: the symmetric matrix $H_{ij} = \partial^2 L / \partial w_i \partial w_j$ of second derivatives of the loss. See [optimiser](optimiser.md#curvature-hessian-and-sharpness).
- **Hessian-vector product**: the product $Hv$, computed as the gradient of $\nabla L^\top v$ without forming $H$. See [gradients](gradients.md#higher-order-gradients-and-double-backpropagation).
- **Heterophily**: the property of a graph whose edges mostly join nodes of different classes. See [structure](structure.md#homophily).
- **Higher-order derivatives**: derivatives of a gradient, obtained by differentiating through the computation that produced it. See [gradients](gradients.md#higher-order-gradients-and-double-backpropagation).
- **Homophily**: the property of a graph whose edges mostly join nodes of the same class, measured for instance by the edge homophily ratio, the fraction of edges whose two ends have the same label. See [structure](structure.md#homophily).
- **Honest-but-curious server**: in federated learning, a server that only observes the shared gradients, as opposed to a malicious server that also chooses the weights it sends. See [gradients](gradients.md#gradient-inversion-in-federated-learning).
- **Hypernetwork**: a network whose output is the weights of another network. See [gradients](gradients.md#names-you-will-meet).

## I

- **iDLG**: DLG with the label first read off the last layer's gradient. See [gradients](gradients.md#names-you-will-meet).
- **Ill-posed problem**: a problem that is not well-posed, that is, whose solution fails to exist, to be unique or to depend continuously on the data. See [differentiable](differentiable.md#ill-posed-problems-and-regularisation).
- **Implicit bias** (also: implicit regularisation): the preference of an optimiser among solutions that minimise the loss equally, which no term of the loss expresses, as opposed to the explicit bias of a regulariser. See [optimiser](optimiser.md#implicit-bias-of-gradient-descent).
- **Implicit differentiation**: computing the gradient of a fixed point from the equation it satisfies, without backpropagating through the iterations. See [parameterisation](parameterisation.md#fixed-points).
- **Inductive bias**: the assumptions of a learning method, beyond the data, that decide which function it returns among those that fit the training data. See [inductive_bias](inductive_bias.md#inductive-bias), [parameterisation](parameterisation.md#inductive-bias-and-priors).
- **Influence functions**: estimating the effect of one training example on a prediction. See [gradients](gradients.md#per-example-gradients-as-data).
- **Initialisation**: the values of the weights before training, drawn at random with a scale set by an initialisation scheme, such as He initialisation, which keeps the size of the signals near constant from layer to layer. See [inductive_bias](inductive_bias.md#inductive-bias), [structure](structure.md#depth-and-residual-connections), [parameterisation](parameterisation.md#siren).
- **Input gradient**: the gradient $\nabla_x L$ of the loss with respect to the input, with one entry per pixel. See [gradients](gradients.md#gradients-with-respect-to-the-input).
- **Input-gradient regularisation**: adding $\lambda$ times the squared norm of the input gradient to the training loss. See [gradients](gradients.md#input-gradient-regularisation-and-double-backpropagation).
- **Integrated gradients**: the input gradient averaged along a straight path from a baseline image to the input, multiplied by the difference between them (Sundararajan et al., 2017). See [gradients](gradients.md#names-you-will-meet).
- **Interpolation**: the prediction of a model between its training inputs. See [parameterisation](parameterisation.md#coordinate-networks), [inductive_bias](inductive_bias.md#activations-with-periodic-structure).
- **Interpolation threshold**: the model size at which a model can just fit its training points; for random features, as many features as points. The peak of double descent sits there. See [optimiser](optimiser.md#double-descent-and-random-features).
- **Interval bound propagation** (also: IBP): pushing a box of allowed inputs through a network, layer by layer, to a box that contains every reachable output, in order to certify predictions. See [gradients](gradients.md#certified-robustness-and-interval-bound-propagation).
- **Invariance**: a function $f$ is invariant to a transformation if transforming the input leaves the output unchanged, $f(g \cdot x) = f(x)$. See [inductive_bias](inductive_bias.md#equivariance-and-invariance), [structure](structure.md#invariance-and-equivariance).
- **Invariance in translation** (lecture 4.4 usage): the title of the slide that motivates the convolution in lecture 4.4; the slide *What convolutions preserve* of the same lecture calls the property equivariance, as this course does. See [inductive_bias](inductive_bias.md#equivariance-and-invariance).
- **Inverse problem** (also: analysis by synthesis): finding the parameters that produced an observation, usually by minimising the mismatch $\lVert F(\theta) - y_{\text{obs}} \rVert^2$ through a forward model $F$. See [differentiable](differentiable.md#inverse-problems).
- **Isomorphic graphs**: two graphs that become the same graph by renumbering the nodes of one of them. See [structure](structure.md#the-weisfeiler-lehman-test).

## J

- **Jacobian** (also: product of Jacobians): the matrix of partial derivatives of one step's outputs with respect to its inputs; the derivative of an unrolled simulation is a product of one Jacobian per step. See [differentiable](differentiable.md#backpropagation-through-an-unrolled-simulation), [differentiable](differentiable.md#products-of-jacobians).

## K

- **KAN** (also: Kolmogorov-Arnold network; KANLayer): a network that puts a learned one-variable curve on every connection, after the Kolmogorov-Arnold representation theorem. See [inductive_bias](inductive_bias.md#kolmogorov-arnold-networks), [differentiable](differentiable.md#names-you-will-meet).

## L

- **L2 penalty**: the term $\frac{\lambda}{2}\lVert w \rVert^2$ added to the loss, whose gradient $\lambda w$ passes through the optimiser with the loss gradient. See [optimiser](optimiser.md#regularisation-ridge-and-weight-decay).
- **Label smoothing**: training against the softened target $q_k = (1 - \varepsilon)[k = y] + \varepsilon / K$ in place of the one-hot label. See [build](build.md#label-smoothing).
- **Laplace approximation**: a Gaussian approximation of the posterior of the weights, centred at the trained weights, with the inverse Hessian of the regularised loss as covariance. See [optimiser](optimiser.md#laplace-approximation).
- **Leaf**: a tensor that a computation starts from and that is marked as needing a gradient (`requires_grad=True`). See [gradients](gradients.md#automatic-differentiation-in-reverse-mode).
- **Learned particle simulators**: graph networks in which particles are nodes and one pass is one time step of a fluid or granular simulation. See [structure](structure.md#names-you-will-meet).
- **Learning curve**: the test performance of a model plotted against the number of training examples, with everything else fixed. See [inductive_bias](inductive_bias.md#learning-curves-and-sample-efficiency).
- **Learning rate** (also: lr): the factor $\eta$ that scales each step of gradient descent, set by the `--lr` option. See [optimiser](optimiser.md#gradient-descent-and-underdetermined-problems), [build](build.md#the-training-loop).
- **Linear scaling rule**: making the learning rate proportional to the batch size. See [optimiser](optimiser.md#names-you-will-meet).
- **Logits**: the real numbers a classifier outputs before the softmax, one per class. See [build](build.md#logits-softmax-and-cross-entropy).
- **Log-softmax**: the logarithm of the softmax, $\log p_k = z_k - \log \sum_j e^{z_j}$, computed stably with the log-sum-exp trick, $\log \sum_j e^{z_j} = m + \log \sum_j e^{z_j - m}$ with $m = \max_j z_j$. See [build](build.md#logits-softmax-and-cross-entropy).
- **Looped network** (also: weight-tied recurrent network; recurrent depth): a network that applies one block again and again to a state, $h_{k+1} = F_\theta(h_k, x)$, an instance of weight tying in which the number of iterations can be chosen at each forward pass; with recall, the input $x$ is given again at every iteration. See [parameterisation](parameterisation.md#weight-tying-and-looped-networks).
- **Loss landscape**: the loss as a function of the parameters, often looked at along a one-dimensional slice. See [differentiable](differentiable.md#non-convex-losses-and-multiple-initialisations).
- **Lp norm**: a norm that measures the size of a perturbation, such as $\lVert \delta \rVert_\infty = \max_i \lvert \delta_i \rvert$ or $\lVert \delta \rVert_2$. See [gradients](gradients.md#adversarial-examples-and-threat-models).

## M

- **Max pooling**: pooling that keeps the maximum of each window; average pooling keeps the mean. See [inductive_bias](inductive_bias.md#pooling-and-global-pooling).
- **MC dropout**: keeping dropout on at test time and averaging predictions over several passes. See [optimiser](optimiser.md#names-you-will-meet).
- **Mean squared error** (also: MSE): the loss $\frac{1}{N}\sum_i (\hat y_i - y_i)^2$. See [inductive_bias](inductive_bias.md#mean-squared-error), [parameterisation](parameterisation.md#coordinate-networks).
- **Message passing** (also: message-passing layer; round): a graph layer that updates every node from its own embedding and the messages $\psi(h_v, h_u)$ computed from its neighbours, combined by an aggregation, with the same weights for every node. See [structure](structure.md#message-passing).
- **Message-passing neural network**: the general framework of messages, aggregation and update for graphs, introduced for molecules (Gilmer et al., 2017). See [structure](structure.md#message-passing), [structure](structure.md#names-you-will-meet).
- **Meta-parameter** (lecture 2.4 usage): the lectures' word for a hyperparameter, a setting such as the architecture or the learning rate that is chosen on the validation set, not learned. See [build](build.md#training-validation-and-test-splits).
- **Mini-batch** (also: batch): a few examples drawn from the training set for one update. See [build](build.md#the-training-loop), [optimiser](optimiser.md#batch-size-and-epochs).
- **Minimum-norm solution**: the solution of smallest L2 norm of an underdetermined system $Aw = b$, equal to $A^{+} b$. See [optimiser](optimiser.md#minimum-norm-solution).
- **MNIST-1D**: a small synthetic data set of one-dimensional signals of 40 numbers in ten classes, made from shifted and distorted shapes. See [inductive_bias](inductive_bias.md#mnist-1d).
- **Momentum** (also: heavy ball): an optimiser that steps along a running sum of past gradients, $v_k = \beta v_{k-1} + g_k$, $w_k = w_{k-1} - \eta v_k$. See [optimiser](optimiser.md#momentum-adam-and-sign-descent).
- **Momentum (lecture 5 form)**: $u_t = \gamma u_{t-1} + \eta g_t$, $w_{t+1} = w_t - u_t$, with the learning rate inside the buffer; the labs write $v_k = \beta v_{k-1} + g_k$, $w_k = w_{k-1} - \eta v_k$. The two agree while $\eta$ is fixed. See [optimiser](optimiser.md#in-the-lectures).
- **Multi-objective problem**: minimising several objectives at once, usually through a weighted sum $\sum_i \alpha_i f_i(w)$ with positive weights (scalarisation). See [optimiser](optimiser.md#several-objectives-and-the-pareto-front).
- **Multiple shooting**: splitting a long trajectory into short pieces whose initial states are fitted too, with penalties that join them up. See [differentiable](differentiable.md#chaos-and-sensitivity-to-initial-conditions).
- **Multiset**: a set in which the same element may occur several times, with no order. See [structure](structure.md#aggregation-and-expressivity).
- **Multi-start optimisation** (also: random restarts): running gradient descent from many initialisations and keeping the best result. See [differentiable](differentiable.md#non-convex-losses-and-multiple-initialisations).
- **Mutation testing**: judging a set of tests by how many planted faults they catch. See [build](build.md#tests-that-observe-behaviour).

## N

- **Negative log-likelihood loss** (also: NLL loss): the loss $-\log p_y$ computed from given log-probabilities (`F.nll_loss`). See [build](build.md#logits-softmax-and-cross-entropy).
- **NeRF** (also: neural radiance field): a coordinate network from 3D position and viewing direction to colour and density, whose pixels are rendered by volume rendering, accumulating colour weighted by density along the camera ray, and which is fitted to photographs. See [differentiable](differentiable.md#gaussian-splatting-and-radiance-fields), [parameterisation](parameterisation.md#names-you-will-meet).
- **Neural cellular automaton** (also: neural cellular automata): a grid of cells in which, at every tick, each cell updates its vector with one small network that sees only its 3 x 3 neighbourhood. See [parameterisation](parameterisation.md#fixed-points).
- **Neural ODE**: a network that defines the derivative of a state, integrated by an ODE solver and trained through it. See [differentiable](differentiable.md#names-you-will-meet).
- **Neural tangent kernel** (also: NTK): the kernel $K(x, x') = \nabla_\theta f_\theta(x)^\top \nabla_\theta f_\theta(x')$, which describes training of very wide networks by gradient descent. See [parameterisation](parameterisation.md#spectral-bias).
- **Node classification** (also: semi-supervised node classification): one prediction per node, read from its final embedding; semi-supervised when only a few nodes are labelled during training. See [structure](structure.md#node-features-and-embeddings).
- **Node embedding** (also: hidden state): the vector $h_v^{(\ell)}$ that a node holds after layer $\ell$ of a graph network. See [structure](structure.md#node-features-and-embeddings).
- **Node features**: the numbers known about each node before any computation, the rows of the input matrix $X$. See [structure](structure.md#node-features-and-embeddings).
- **Noise level** (also: sigma): the standard deviation $\sigma$ of the Gaussian noise added to a data point, $z = x + \sigma e$, the course-wide name and symbol for the amount of noise. See [parameterisation](parameterisation.md#deep-image-prior-and-early-stopping).
- **Null space**: the set of vectors $u$ with $Au = 0$, which can be added to a solution of $Aw = b$ without changing the fit. See [optimiser](optimiser.md#gradient-descent-and-underdetermined-problems), [differentiable](differentiable.md#ill-posed-problems-and-regularisation).

## O

- **Optimisation**: the question whether training, by gradient descent from a random initialisation for a given number of steps, finds parameters that fit the target. See [inductive_bias](inductive_bias.md#approximation-optimisation-and-generalisation).
- **Overfitting**: fitting the training examples, noise included, so closely that the error on new data is much higher; overfitting a small batch of examples on purpose is a sanity check of training code. See [build](build.md#overfitting-a-small-batch).
- **Over-parameterised**: said of a model with more weights than training examples, which can fit the training set in many ways. See [optimiser](optimiser.md#gradient-descent-and-underdetermined-problems).
- **Oversmoothing**: node embeddings becoming increasingly similar as message-passing layers are stacked. See [structure](structure.md#oversmoothing).
- **Over-squashing**: information from many distant nodes having to pass through few edges and fixed-size vectors. See [structure](structure.md#names-you-will-meet).
- **Overthinking**: a loss of accuracy when a looped network runs for more iterations than needed. See [parameterisation](parameterisation.md#weight-tying-and-looped-networks).

## P

- **Padding**: adding positions around the border of the input so that a convolution's output keeps the input's size, filled with zeros (zero padding, the default) or with the values from the opposite side (circular padding). See [inductive_bias](inductive_bias.md#padding).
- **Parameterisation**: a map $\theta \mapsto f_\theta$ from a vector of weights to a function. See [parameterisation](parameterisation.md#inductive-bias-and-priors).
- **Pareto front**: the objective values of the Pareto-optimal points, where a point is Pareto optimal if no other point is at least as good on every objective and strictly better on one; these points form the Pareto set. See [optimiser](optimiser.md#several-objectives-and-the-pareto-front).
- **PCGrad**: a multi-task method that, when two task gradients conflict, projects each onto the plane perpendicular to the other. See [optimiser](optimiser.md#several-objectives-and-the-pareto-front).
- **Per-example gradient**: the gradient of the loss of one training example with respect to the weights. See [gradients](gradients.md#per-example-gradients-as-data).
- **Permutation invariance**: invariance to renumbering the elements of a set or the nodes of a graph, $F(QX, QAQ^\top) = F(X, A)$ (the lecture 13 notes write a renumbering as $\sigma(X) = PX$); permutation equivariance, required of a permutation-equivariant node-level network, asks instead that renumbering the nodes renumber the outputs, $F(QX, QAQ^\top) = Q\,F(X, A)$. See [inductive_bias](inductive_bias.md#permutation-invariance-and-deep-sets), [structure](structure.md#invariance-and-equivariance).
- **Perturbation budget** (also: epsilon): the radius $\varepsilon$ of the ball of allowed changes in a threat model. See [gradients](gradients.md#adversarial-examples-and-threat-models).
- **PGD** (also: projected gradient descent; basic iterative method): an attack that takes several signed gradient steps on the input, each followed by projection back onto the allowed set. See [gradients](gradients.md#fgsm-and-pgd).
- **Piecewise linear**: a function made of straight pieces joined at bends, as computed by a ReLU network. See [inductive_bias](inductive_bias.md#universal-approximation).
- **PINN** (also: physics-informed neural network): a network trained to satisfy a differential equation, through a residual term evaluated at collocation points, and its initial conditions. See [differentiable](differentiable.md#physics-informed-neural-networks).
- **Plenoxels**: a radiance field stored as a sparse voxel grid with a total-variation regulariser, without a network. See [differentiable](differentiable.md#names-you-will-meet).
- **Pooling**: summarising each small window of a feature map by one number, separately for each channel. See [inductive_bias](inductive_bias.md#pooling-and-global-pooling).
- **Positional encoding**: information about the position of each token added to its embedding: a learned position embedding per position, a fixed sinusoidal encoding, or a relative encoding such as RoPE, which rotates queries and keys by an angle proportional to the position. See [parameterisation](parameterisation.md#fourier-features).
- **Power iteration**: finding the largest eigenvalue of a matrix by multiplying a vector by it again and again; with Hessian-vector products it gives the sharpness. See [optimiser](optimiser.md#curvature-hessian-and-sharpness), [gradients](gradients.md#higher-order-gradients-and-double-backpropagation).
- **Prefix parity**: a task that outputs, at every position of a bit string, whether the number of ones so far is odd. See [parameterisation](parameterisation.md#weight-tying-and-looped-networks).
- **Prior**: a preference among hypotheses held before the data is seen; the course also uses the word loosely for the functions a parameterisation and its training reach easily, and calls an image prior a regulariser that favours natural-looking images. See [parameterisation](parameterisation.md#inductive-bias-and-priors), [differentiable](differentiable.md#ill-posed-problems-and-regularisation), [gradients](gradients.md#activation-maximisation).
- **Progressive loss**: a loss for looped networks that runs a random number of iterations without gradient, then a random number with gradient, and scores the answer. See [parameterisation](parameterisation.md#weight-tying-and-looped-networks).
- **Pseudoinverse** (also: Moore-Penrose inverse): the matrix $A^{+}$ for which $A^{+} b$ is the least-squares solution of smallest norm. See [optimiser](optimiser.md#minimum-norm-solution).
- **PSNR** (also: peak signal-to-noise ratio): the picture quality $10 \log_{10}(1 / \mathrm{MSE})$ in decibels for pixel values in $[0, 1]$; higher is better. See [gradients](gradients.md#psnr), [parameterisation](parameterisation.md#psnr), [differentiable](differentiable.md#psnr).

## R

- **Radon transform**: the map from a function to all its projections, the line integrals $p_\theta(s)$ along parallel rays in each direction; arranged as an image over $\theta$ and $s$ they form the sinogram. See [differentiable](differentiable.md#computed-tomography-and-the-radon-transform).
- **Random features**: a linear model on fixed, randomly chosen nonlinear features, of which only the output weights are fitted. See [optimiser](optimiser.md#double-descent-and-random-features).
- **Rank correlation** (also: Spearman correlation): the correlation between two rankings, used to compare saliency maps. See [gradients](gradients.md#saliency-maps-and-their-sanity-checks).
- **Receptive field**: the region of the input, or the set of nodes, that can affect one unit. See [inductive_bias](inductive_bias.md#convolution), [structure](structure.md#message-passing).
- **Regulariser** (also: regularisation): a term added to the loss, or a change to the update, that favours some solutions over others independently of the data. See [optimiser](optimiser.md#regularisation-ridge-and-weight-decay), [differentiable](differentiable.md#ill-posed-problems-and-regularisation).
- **ReLU**: the activation $\max(0, u)$. See [inductive_bias](inductive_bias.md#universal-approximation), [differentiable](differentiable.md#differentiable-almost-everywhere).
- **Reparameterisation**: storing a constrained parameter through an unconstrained one, such as $\log \sigma$ for a positive width. See [differentiable](differentiable.md#differentiable-rendering-with-2d-gaussians).
- **Residual connection** (also: skip connection): adding a layer's input to its output, $h^{(\ell+1)} = h^{(\ell)} + F^{(\ell)}(h^{(\ell)})$. See [structure](structure.md#depth-and-residual-connections).
- **Ridge regression**: least squares with an L2 penalty, $\min_w \lVert F w - y \rVert^2 + \lambda \lVert w \rVert^2$. See [optimiser](optimiser.md#regularisation-ridge-and-weight-decay).
- **Robust accuracy**: the fraction of test examples classified correctly under every change allowed by the threat model. See [gradients](gradients.md#adversarial-examples-and-threat-models).
- **Runge-Kutta method**: an ODE solver that evaluates the field more than once per step, with a smaller error than Euler for the same step size; Heun's method is the simplest of this kind. See [differentiable](differentiable.md#simulators-and-the-euler-method).

## S

- **Saliency map**: an image of how sensitive a class logit is to each pixel, in its simplest form the absolute input gradient; gradient times input multiplies it by the pixel value. See [gradients](gradients.md#saliency-maps-and-their-sanity-checks).
- **SAM** (also: sharpness-aware minimisation; in the lecture 7 supplement SAM is the Segment Anything model): an update that takes the gradient at the worst point in a small ball around the weights. See [optimiser](optimiser.md#sharpness-aware-minimisation).
- **Sample efficiency**: a model is more sample-efficient than another if it needs fewer training examples to reach a given accuracy. See [inductive_bias](inductive_bias.md#learning-curves-and-sample-efficiency).
- **Sanity check**: a quick test of a property any correct training code must have. See [build](build.md#names-you-will-meet), [build](build.md#overfitting-a-small-batch).
- **Sanity checks for saliency maps**: tests of whether a saliency map changes when the model or the data change: the model randomisation test replaces the trained weights by random ones, and the data randomisation test trains on randomly permuted labels. See [gradients](gradients.md#saliency-maps-and-their-sanity-checks).
- **Score (conformal prediction)**: a function $s(x, y)$ that is large when $y$ is a poor answer for $x$, from which conformal prediction builds its sets. See [optimiser](optimiser.md#conformal-prediction).
- **Seed**: the number that starts a pseudo-random number generator, so that the same seed gives the same sequence of random choices. See [build](build.md#seeds-and-determinism).
- **Self-loop**: an edge from a node to itself, added as $\tilde A = A + I$ so that message passing keeps part of each node's own vector. See [structure](structure.md#adjacency-and-degree).
- **Semi-implicit Euler** (also: symplectic Euler): the Euler variant that updates the velocity first and then moves the position with the new velocity. See [differentiable](differentiable.md#simulators-and-the-euler-method).
- **SGD** (also: stochastic gradient descent): gradient descent with the gradient estimated on a mini-batch. See [build](build.md#the-training-loop), [optimiser](optimiser.md#batch-size-and-epochs).
- **Sharpness**: the largest eigenvalue $\lambda_{\max}(H)$ of the Hessian of the loss. See [optimiser](optimiser.md#curvature-hessian-and-sharpness).
- **Sign descent** (also: signSGD): an optimiser that steps along the sign of each coordinate of the gradient. See [optimiser](optimiser.md#momentum-adam-and-sign-descent).
- **Signed distance function** (also: SDF): the distance from a point to the boundary of a shape, negative inside and positive outside, so that the boundary is its zero level set and its gradient there is the outward surface normal. See [parameterisation](parameterisation.md#signed-distance-functions).
- **SiLU**: the activation $u / (1 + e^{-u})$, the input times its sigmoid. See [parameterisation](parameterisation.md#coordinate-networks), [differentiable](differentiable.md#physics-informed-neural-networks).
- **Sine activation**: the activation $\sigma(u) = \sin u$. See [inductive_bias](inductive_bias.md#activations-with-periodic-structure).
- **SIREN**: a coordinate network with sine activations $\sin(\omega_0(W h + b))$ and a matching initialisation. See [parameterisation](parameterisation.md#siren).
- **SmoothGrad**: a saliency map averaged over noisy copies of the input (Smilkov et al., 2017). See [gradients](gradients.md#saliency-maps-and-their-sanity-checks).
- **Snake**: the activation $u + \frac{1}{a}\sin^2(a u)$. See [inductive_bias](inductive_bias.md#activations-with-periodic-structure).
- **Soft edge**: a pen-stroke edge drawn with a sigmoid of the distance to the stroke, $\operatorname{sigmoid}((r - d) / s)$, which becomes a step as the softness $s$ goes to 0. See [differentiable](differentiable.md#continuation-and-annealing).
- **Softmax**: the map $p_k = e^{z_k} / \sum_j e^{z_j}$ from logits to probabilities. See [build](build.md#logits-softmax-and-cross-entropy).
- **Softplus**: the positive, differentiable function $\log(1 + e^z)$. See [differentiable](differentiable.md#representations-of-an-unknown-function).
- **Spectral bias**: a systematic dependence of the speed at which gradient descent fits a frequency component of the target on its frequency. See [parameterisation](parameterisation.md#spectral-bias), [differentiable](differentiable.md#spectral-bias-and-fourier-features).
- **Spectrogram**: the magnitude of the short-time Fourier transform of a sound, which measures the energy at each frequency in short windows and discards the phase; the waveform distance instead compares two sounds sample by sample. See [differentiable](differentiable.md#harmonics-amplitudes-and-phases).
- **Stability limit**: the largest sharpness at which gradient descent with a given learning rate is still stable on a quadratic, called the limit in the handout. See [optimiser](optimiser.md#stability-of-gradient-descent), [optimiser](optimiser.md#edge-of-stability).
- **Stationary kernel**: a kernel that depends on its two inputs only through their difference $p - p'$. See [parameterisation](parameterisation.md#fourier-features).
- **Steerable network**: an equivariant network for continuous groups whose filters are built from fixed basis functions. See [structure](structure.md#equivariant-networks).
- **Step size** (lecture 5 usage): the lectures\' second name for the learning rate $\eta$; this course says learning rate, and keeps "step size" for the step of a numerical method (Euler, Langevin). See [build](build.md#in-the-lectures), [optimiser](optimiser.md#in-the-lectures).
- **Stochastic block model**: a random graph that joins two nodes with a probability that depends only on their groups. See [structure](structure.md#homophily).
- **Straight-through estimator**: treating a rounding or a step as the identity in the backward pass. See [gradients](gradients.md#names-you-will-meet).
- **Stride**: the step between neighbouring positions at which a filter is applied. See [inductive_bias](inductive_bias.md#convolution).
- **Surrogate gradient**: a smooth stand-in for the derivative of a spike in the backward pass. See [gradients](gradients.md#names-you-will-meet).
- **Symmetry**: a transformation of the input that should not change the answer of a task, or should change it in a predictable way. See [structure](structure.md#invariance-and-equivariance).

## T

- **Test set**: labelled data used once, at the end, to estimate how well the final model does on new data. See [build](build.md#training-validation-and-test-splits).
- **Test-time augmentation** (also: TTA): averaging the predictions of a normally trained model over several transformed copies of the input, as AlexNet did with five crops and their reflections (lecture 8.2). See [structure](structure.md#group-averaging-and-test-time-augmentation).
- **Threat model**: the set of changes an attacker may make, or the abilities an attacker is assumed to have. See [gradients](gradients.md#adversarial-examples-and-threat-models), [gradients](gradients.md#gradient-inversion-in-federated-learning).
- **Tiny Recursive Model** (also: TRM): a small network applied recursively to refine a latent state and an answer, evaluated on puzzle benchmarks. See [parameterisation](parameterisation.md#weight-tying-and-looped-networks).
- **Total variation**: a penalty on the absolute differences between neighbouring pixels. See [gradients](gradients.md#activation-maximisation), [differentiable](differentiable.md#ill-posed-problems-and-regularisation).
- **Training loop**: the repeated update on a mini-batch: forward pass, loss, backward pass, step, and zero the gradients (`optimiser.zero_grad()`), since `loss.backward()` adds to the stored ones. See [build](build.md#the-training-loop).
- **Training set**: the labelled data on which the parameters are fitted. See [build](build.md#training-validation-and-test-splits).
- **Transferability**: adversarial examples made on one network often fool another trained on the same task. See [gradients](gradients.md#names-you-will-meet).

## U

- **Underdetermined problem** (also: underdetermined): a system with fewer independent equations than unknowns, which has infinitely many exact solutions. See [optimiser](optimiser.md#gradient-descent-and-underdetermined-problems).
- **Universal approximation theorem**: the theorem that a network with one hidden layer and a non-polynomial continuous activation can approximate any continuous function on a closed and bounded set to any accuracy. See [inductive_bias](inductive_bias.md#universal-approximation).
- **Update** (also: step; iteration): one change of the parameters, computed from one gradient estimate. See [optimiser](optimiser.md#batch-size-and-epochs), [build](build.md#the-training-loop).

## V

- **Validation set**: labelled data used to make choices such as the architecture or the learning rate. See [build](build.md#training-validation-and-test-splits).
- **Vanishing gradients** (also: vanishing signal): signals and gradients that shrink geometrically with depth or with the number of steps. See [structure](structure.md#depth-and-residual-connections).
- **Vision Transformer** (also: ViT): a Transformer applied to an image cut into patches. See [inductive_bias](inductive_bias.md#names-you-will-meet).

## W

- **Weight decay**: shrinking the weights by a fixed fraction at every update, in addition to the optimiser's step. Lecture 5 uses the name for an L2 penalty, which gives the same update only for plain gradient descent. See [optimiser](optimiser.md#regularisation-ridge-and-weight-decay).
- **Weight sharing**: using the same weights at every position, as a convolution does, or for every element, as Deep Sets does; in a convolution it builds in locality (each output depends on a small neighbourhood) and stationarity (a pattern means the same thing everywhere). See [inductive_bias](inductive_bias.md#weight-sharing).
- **Weight tying**: using the same weights in several places of a network; in this course one block reused at every iteration of a looped network, and in lecture 14.1 the output layer of a language model reusing the matrix of token embeddings. See [parameterisation](parameterisation.md#weight-tying-and-looped-networks).
- **Weisfeiler-Lehman test** (also: WL test; colour refinement): a heuristic test of graph isomorphism that repeatedly recolours every node from its own colour and the multiset of its neighbours' colours. See [structure](structure.md#the-weisfeiler-lehman-test).
