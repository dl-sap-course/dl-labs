# Inductive bias with a single example: theory

This note gives the background of the lab: the inductive bias of a parameterisation, coordinate networks and the encodings of their input, the spectral bias of gradient descent and its explanation by the neural tangent kernel, the deep image prior, signed distance functions and the eikonal equation, and networks that apply one block again and again. The code is mostly in `src/dllabs/fields/` (`encodings.py`, `signals.py`), `src/dllabs/bias/image_prior.py`, `src/dllabs/recursive/thinker.py` and `src/dllabs/automata/neural_ca.py`.

## In the lectures

- Lecture 2.3, *Bias-variance dilemma* (slide *The penalty is a Gaussian prior*), Lecture 5.4, *L2 and L1 penalties*, and Lecture 2 notes §3.2 *A Bayesian reading of regularization*: a penalty on the weights read as a prior, the sense in which this lab says "prior". In this lab the prior comes from the parameterisation, not from a penalty.
- Lecture 3.4, part 2 *Universal approximation*: a network with one hidden layer can approximate any continuous function, given enough units; the slide *What the theorem does not say* lists what it leaves open.
- Lecture 3.6, *Back-propagation*: the chain rule as a product of Jacobians, which is also how the gradient with respect to the input is computed.
- Lecture 4.1, *DAG networks*, with Lecture 4 notes §1.7 *Weight sharing and Siamese networks*: weight sharing, with the gradients of all the uses of a parameter summed; weight tying and looped networks are this taken to every layer.
- Lecture 4.2, *Autograd*, its part 2, *The autograd machinery*, and its slide *Higher-order derivatives*: gradients of any quantity with respect to any tensor, and derivatives of a gradient with `create_graph=True`. The paragraph *Higher-order derivatives* of Lecture 4 notes §2.4 *Controlling the graph* differentiates the squared norm of a gradient, the computation of the eikonal regulariser, and Exercise 5 (*Hessian–vector products*) of the same notes uses two calls to `torch.autograd.grad` in the same way.
- Lecture 4.4, *Convolutions*: the same small linear map applied at every position, the assumption built into the convolutional network of Part 4 and of the neural cellular automaton of module M4.
- Lecture 5.5, *Parameter initialization*, with Lecture 5 notes §5.2 *Variance analysis*: choosing the scale of the initial weights so that activations keep their size from layer to layer, the principle behind the SIREN initialisation.
- Lecture 6.1, *Benefits of depth*, with Lecture 6 notes §1.2 *Counting linear pieces*: a ReLU network's output is piecewise linear, and its pieces can be counted.
- Lecture 6.5, *Residual networks*: the residual block, used in the looped network of module M2.
- Lecture 7.3, *Denoising autoencoders*, with Lecture 7 notes §3.4 *Noise2Noise* and §3.5 *Super-resolution*: networks that remove noise from pictures and enlarge them, trained on many examples. Parts 3 and 4 ask the same of one picture, with no training set.
- Lecture 12.1, *Recurrent neural networks*, slides *A recurrent state*, *Backpropagation through time* and *Depth through time*, with Lecture 12 notes §3.1 *A recurrent state* and §3.2 *Backpropagation through time*: one function applied at every step with the same parameters, trained through the unrolled graph, whose depth grows with the number of steps. Module M2's looped network is a recurrent network over depth instead of time.
- Lecture 12.2, *LSTM and GRU*, slide *Gradient norm clipping*, with Lecture 12 notes §4.5 *Gradient norm clipping*: rescaling a gradient whose norm is too large, used when the rule of module M4 is trained.
- Lecture 13.3, *Transformer networks*, slide *Encoder, decoder and positional encoding*, with Lecture 13 notes §7.4 *Sinusoidal positional encoding*: fixed sines and cosines of a token's position, added to its embedding; a relative of the Fourier features of Part 1, with fixed frequencies.
- Lecture 14.1, *From text to tokens*, slide *Weight tying*: the same term for another kind of sharing, the output layer of GPT-2 reusing the matrix of token embeddings.
- The Segment Anything supplement to Lecture 7, §2.3 *Prompt encoder*: SAM encodes the position of a point with the random Fourier features of Tancik et al. (2020).

What this lab adds: none of the lectures fits a network to a single example. Coordinate networks, spectral bias, the deep image prior, SIREN, signed distance functions and the eikonal equation are not in the lectures; their sections below are self-contained. Random Fourier features appear only in the Segment Anything supplement, as an encoding of a point, and the section on them below is self-contained too. Early stopping is not taught either; the "early evaluation stopping" of lecture 2.4 is something else, stopping an investigation as soon as the results look good.

| In the lectures | In this lab |
|---|---|
| layer $l$: $x^{(l)} = \sigma(w^{(l)} x^{(l-1)} + b^{(l)})$, $\sigma$ the activation (lectures 3 and 6) | $h_{l+1} = \sin(\omega_0 (W_l h_l + b_l))$ for a SIREN; $\sigma$ is the noise level of Part 4 |
| parameters $w, b$ | $\theta$, all the parameters together, and the network $f_\theta$ |
| loss $L$ | $\mathcal{L}(\theta)$ |
| residual block $y = \sigma(x + f(x))$, activation after the addition (lecture 6.5) | $h_{k+1} = h_k + F_\theta([h_k, x])$, no activation after the addition |
| $\mathcal{N}(0, \xi)$ with $\xi$ a standard deviation (lecture 2 notes) | $\mathcal{N}(0, s^2 I)$, the second argument a variance |
| $h_t = \Phi(x_t, h_{t-1}; w)$: recurrent state $h$, a new input $x_t$ at each time step $t$ (lecture 12.1) | $h_{k+1} = F_\theta(h_k, x)$: state $h$, the same input $x$ at every iteration $k$ |
| $\gamma(p) = [\sin(2\pi B(2p - 1)), \cos(2\pi B(2p - 1))]$, $p \in [0, 1]^2$, $B$ a random matrix whose entries have scale $\sigma$ (Segment Anything supplement) | $\gamma(p) = [\sin(b_j^\top p), \cos(b_j^\top p)]_j$, no $2\pi$, $b_j \sim \mathcal{N}(0, s^2 I)$; $\sigma$ is the noise level of Part 4 |
| $\mathrm{PE}_{t,2i} = \sin(t / 10000^{2i/d})$, $t$ a token's position (lecture 13 notes) | $p$ for a coordinate; $t$ is the training time of gradient flow in the section on spectral bias |
| weight tying: the output layer reuses the embedding matrix (lecture 14.1) | weight tying: one block reused at every iteration |

## Inductive bias and priors

The **inductive bias** of a learning method is the set of assumptions that decides which function it returns among the many that fit the training data equally well. The lab "Inductive bias" met it through architectures: a convolution (Lecture 4.4) assumes that the same local pattern can appear anywhere, which is translation equivariance.

A network is a **parameterisation**: a map $\theta \mapsto f_\theta$ from a vector of weights to a function. Two parameterisations can describe the same set of functions and still behave differently under training, because gradient descent from a random initialisation reaches some functions much sooner than others. The inductive bias therefore comes from three things together: the architecture, the encoding of the input, and the training procedure (initialisation, optimiser, number of steps).

With a large data set, the data pins down the function almost everywhere that matters, and the bias decides only the details. With a single example (one signal, one picture, one shape) the data fixes the function only at the training points, and the bias decides everything else. In that setting the bias plays the role that a **prior** plays in Bayesian inference: a preference among hypotheses, held before the data is seen. In this lab the word is used loosely, for "the functions that the parameterisation and the training reach easily"; there is no explicit probability distribution over functions.

## Coordinate networks

A **coordinate network** takes a coordinate as input (a position $x$ on a line, a pixel position $p = (p_1, p_2)$, a point in space) and returns the value of a signal there (an amplitude, a brightness, a distance). Fitted to one signal, its weights store that signal. This use of a network is called an **implicit neural representation** (INR), or a **neural field**.

A training set for a coordinate network is a set of pairs (coordinate, value) taken from the one signal. The loss in this lab is the **mean squared error (MSE)**

$$\mathcal{L}(\theta) = \frac{1}{N} \sum_{k=1}^{N} \big(f_\theta(p_k) - y_k\big)^2,$$

except in Part 5, which uses the absolute error. In this lab the **plain network** (`MLP` in `src/dllabs/models/mlp.py`, used through `field` in `src/dllabs/fields/encodings.py`) is a multilayer perceptron with three hidden layers and SiLU activations, $\mathrm{SiLU}(u) = u / (1 + e^{-u})$. It is called plain because it receives the raw coordinate.

Two kinds of question can be asked of a fitted coordinate network:

- **Interpolation**: its value between the training coordinates, for instance on a finer grid of pixels than the one it was trained on.
- **Extrapolation**: its value outside the region the training coordinates cover.

Neither is constrained by the loss. What the network returns there is decided by its inductive bias.

## How much of a wave is drawn

To follow which frequencies a network has learned, Part 1 writes the network's output $f_\theta(x)$ on the training points as a least-squares fit

$$f_\theta(x) \approx c_0 + c_1 x + \sum_{k} \big(a_k \sin(2\pi k x) + b_k \cos(2\pi k x)\big),$$

with one sine and one cosine for each frequency $k$ of the target (the number of periods on $[0, 1]$). The **amplitude** of the wave with $k$ periods in the output is $\sqrt{a_k^2 + b_k^2}$, whatever its phase; divided by that wave's amplitude in the target, it is 1 when the output holds all of the wave and 0 when it holds none. The constant and the straight line $c_0 + c_1 x$ are in the fit so that they do not count as part of a wave: a sine and a line are far from orthogonal on $[0, 1]$, so a plain projection of a straight-line output on $\sin(2\pi x)$ would credit it with much of the slowest wave. The code is `amplitudes` in `src/dllabs/fields/signals.py`.

## Spectral bias
<!-- after: encoding -->

Any reasonable signal on an interval can be written as a sum of sines and cosines of different frequencies (its **Fourier series**). The **frequency** of a component is the number of periods it completes per unit of the coordinate; low frequencies are slow variations, high frequencies are fine detail and sharp edges.

**Spectral bias** (Rahaman et al., 2019) is the name for a systematic dependence of the speed of learning on frequency: a network trained by gradient descent does not fit all the frequency components of a target at the same rate, and the order in which it fits them is the same across targets. It concerns the speed of learning, not what the network can represent: a network that can represent a function may still take a very long time to reach it from a random initialisation. Part 1 measures the order for the plain network of this lab.

**An explanation via the neural tangent kernel.** For a very wide network trained with a small learning rate, the weights move little, and the network behaves like its linearisation around the initialisation $\theta_0$:

$$f_\theta(x) \approx f_{\theta_0}(x) + \nabla_\theta f_{\theta_0}(x)^\top (\theta - \theta_0).$$

The **neural tangent kernel** (NTK, Jacot et al., 2018) is $K(x, x') = \nabla_\theta f_{\theta}(x)^\top \nabla_\theta f_{\theta}(x')$. Under gradient flow on the MSE over training points $x_1, \dots, x_N$, the vector of residuals $r = f_\theta(X) - y$ then evolves as

$$\frac{dr}{dt} = -\eta\, K r, \qquad K_{kl} = K(x_k, x_l),$$

with $\eta$ the learning rate (up to a constant factor from the loss). Write $r$ in the eigenvectors $v_j$ of the kernel matrix, with eigenvalues $\lambda_j \ge 0$: the component along $v_j$ decays as $e^{-\eta \lambda_j t}$. Components with large eigenvalues are fitted quickly, those with small eigenvalues slowly. In this picture, spectral bias is a statement about how the eigenvalues depend on the frequency of their eigenvectors, which in turn depends on the architecture and on the encoding of the input. The argument is exact only in the infinite-width limit; for finite networks it is a heuristic. It assumes plain gradient descent and a network wide enough, and parameterised so, that its features barely move during training (the lazy regime, Chizat, Oyallon and Bach, 2019). The networks of this lab are trained with Adam at width 128, so the kernel picture explains the direction of the effect, not its numbers. For networks with biases, Basri et al. (2019) derive how the learning time grows with frequency and check it against trained networks.

## Fourier features

A **Fourier feature mapping** replaces the coordinate $p \in \mathbb{R}^D$ by sines and cosines of it before the network sees it. With **random Fourier features** (Tancik et al., 2020) the frequencies are drawn once at random and then fixed:

$$\gamma(p) = \big[\sin(b_1^\top p),\ \cos(b_1^\top p),\ \dots,\ \sin(b_m^\top p),\ \cos(b_m^\top p)\big], \qquad b_j \sim \mathcal{N}(0,\ s^2 I).$$

The network then computes $f_\theta(\gamma(p))$. In the code (`FourierFeatures` in `src/dllabs/fields/encodings.py`) there are $m = 64$ frequencies, so the network receives 128 numbers, and $s$ is the option `--scale`. The paper writes $\sin(2\pi b^\top p)$ with $p \in [0, 1]$; the code has no factor $2\pi$, so its scale is not numerically the paper's $\sigma$ (the docstring gives the conversion). SAM's prompt encoder (Segment Anything supplement, §2.3 *Prompt encoder*) uses the paper's form, with the coordinates first mapped to $[-1, 1]$.

The sinusoidal positional encoding of the Transformer (Lecture 13 notes §7.4) is a deterministic relative: the position $t$ of a token is mapped to sines and cosines at fixed frequencies $10000^{-2i/d}$ that fall geometrically with $i$, instead of random ones.

The standard deviation $s$ is the **bandwidth** of the encoding: it sets the typical frequency of the features, and so how fast the inputs to the network can vary with $p$. In the NTK picture, the encoding turns the kernel into an approximately **stationary** one, a function of $p - p'$ only, whose width is set by $s$ (Tancik et al., 2020). The features are not tuned to the target: none of the $b_j$ need equal a frequency of the signal, and the network has to combine them.

![Three panels with three random Fourier features sin(b_j p) of a coordinate p in [0, 1], for bandwidths s = 3, 15 and 60.](figures/parameterisation-fourier-features.svg)

*The encoding alone, before any network: the larger $s$, the faster the features typically vary with $p$, though each $b_j$ is drawn at random.*

## PSNR

Picture quality is reported as the **peak signal-to-noise ratio** (PSNR), in decibels (dB):

$$\mathrm{PSNR} = 10 \log_{10} \frac{1}{\mathrm{MSE}},$$

for brightness values in $[0, 1]$, where the largest possible value (the peak) is 1. Higher is better. A gain of 10 dB divides the MSE by 10; a gain of about 6 dB divides it by 4, which halves the root-mean-square error of a pixel. The code is `psnr` in `src/dllabs/fields/signals.py`. The picture of Parts 2 and 3 has values between -1 and 1, and the same formula is applied to it, so its PSNR values are comparable among themselves but not with the PSNR of a picture in $[0, 1]$ (Part 4).

Two PSNR values are compared in Part 2: on the **training pixels**, which measures how well the network fits what it was given, and on **held-out pixels**, which it never saw, which measures generalisation.

## Deep image prior and early stopping

The **deep image prior** (Ulyanov et al., 2018) restores one corrupted image with no training data. A convolutional encoder-decoder $g_\theta$ receives a fixed random input $z$, and its weights are fitted to the corrupted image $x_{\text{noisy}}$ alone:

$$\min_\theta\ \big\lVert g_\theta(z) - x_{\text{noisy}} \big\rVert^2 .$$

The restored image is the output $g_\theta(z)$ at a chosen iteration of training; no clean image is ever used, so whatever the output gains over the noisy picture comes from the inductive bias of the architecture and of gradient descent. The lab asks whether such a gain exists, when, and for which parameterisations. The lab's version is `Generator` in `src/dllabs/bias/image_prior.py`, with four ways of producing the picture, and the noisy picture is the clean one plus Gaussian noise of noise level $\sigma = 0.15$.

**Early stopping** ends training before convergence, usually at the step where the error on held-out data is lowest.

Lecture 7.3 restores pictures the other way: a denoising autoencoder, or Noise2Noise (Lehtinen et al., 2018), is trained on many corrupted pictures and then applied to new ones. The deep image prior has no training set, only the one picture it restores.

## Signed distance functions

A shape in the plane (or a solid in space) can be stored as a function. Its **signed distance function** (SDF) gives, at every point $p$, the distance from $p$ to the nearest point of the boundary, with a sign:

$$d(p) = \begin{cases} -\operatorname{dist}(p, \partial\Omega) & p \text{ inside the shape } \Omega,\\ +\operatorname{dist}(p, \partial\Omega) & p \text{ outside}, \end{cases}$$

so the boundary $\partial\Omega$ is the set where $d = 0$, the **zero level set**. For a circle of radius $r$ centred at the origin, $d(p) = \lVert p \rVert - r$. The sign convention (negative inside) is the one of the code, `src/dllabs/fields/signals.py`.

![The signed distance function of a circle as a colour map, negative inside and positive outside, with its level lines, the zero level set drawn thick and arrows for the gradient at eight boundary points.](figures/parameterisation-sdf.svg)

*The thick circle is the zero level set; the arrows on it are the outward normals.*

The gradient $\nabla d(p)$ points in the direction in which the distance grows fastest. On the boundary it is the outward **surface normal**, which is what a renderer needs for shading. DeepSDF (Park et al., 2019) fits a network to signed distances of many shapes; in this lab a coordinate network $f_\theta(p)$ is fitted to one.

## The eikonal equation

A signed distance function satisfies the **eikonal equation**

$$\lVert \nabla d(p) \rVert = 1,$$

at every point where $d$ is differentiable. The handout's derivation shows why, and where it can fail. The name comes from optics, where the same equation describes the travel time of light fronts.

The **eikonal regulariser** (Gropp et al., 2020) adds this equation to the loss of a network $f_\theta$ that should be a distance function:

$$\mathcal{L}(\theta) = \frac{1}{N}\sum_{k} \big| f_\theta(p_k) - d_k \big| \;+\; w\ \mathbb{E}_{p}\Big[\big(\lVert \nabla_p f_\theta(p) \rVert - 1\big)^2\Big],$$

where the expectation is over random points $p$ of the square and $w$ is the option `--penalty`. The gradient $\nabla_p f_\theta$ is taken with respect to the **input** $p$, not the weights. Autograd computes it like any other gradient (`input_gradient` in `src/dllabs/labs/parameterisation/fit_sdf.py`, with `torch.autograd.grad`). Because the loss contains a gradient, training needs the derivative of that gradient with respect to $\theta$; `create_graph=True` keeps the graph of the first derivative so that backpropagation can go through it (double backpropagation). The paragraph *Higher-order derivatives* of Lecture 4 notes §2.4 does the same computation on a small function: it differentiates the squared norm of a gradient.

## SIREN

A **SIREN** (sinusoidal representation network, Sitzmann et al., 2020) is a coordinate network whose activation is a sine:

$$h_{l+1} = \sin\big(\omega_0 (W_l h_l + b_l)\big).$$

The factor $\omega_0$ multiplies the pre-activation of every layer. The paper prescribes an initialisation that keeps the distribution of activations the same from layer to layer: the first layer's weights uniform in $[-1/n, 1/n]$, the others uniform in $[-\sqrt{6/n}/\omega_0,\ \sqrt{6/n}/\omega_0]$, with $n$ the number of inputs of the layer. The bound $\sqrt{6/n}/\omega_0$ gives $\omega_0 W_l$ the variance $2/n$, the same as the He initialisation of Lecture 5.5; there the 2 makes up for the ReLU zeroing half of its inputs, here for the outputs of a sine having variance $1/2$. `sine_network` in `src/dllabs/fields/encodings.py` follows it, with $\omega_0$ given by `--scale`.

## Weight tying and looped networks

In an ordinary deep network every layer has its own weights. **Weight tying** uses the same weights in several places. A **weight-tied recurrent network**, also called a **looped network** or a network with recurrent depth, applies one block $F_\theta$ again and again to a state $h$:

$$h_{k+1} = F_\theta(h_k, x), \qquad k = 0, 1, \dots, K - 1,$$

and reads the answer from $h_K$. It is a recurrent network (Lecture 12.1, *Recurrent neural networks*) whose recurrence runs over depth instead of over time. Lecture 12.1 makes the converse point on its slide *Depth through time*: a recurrent network unfolded in time is a deep network, kept trainable by a pass-through like the residual connection below. Lecture 14.1 uses "weight tying" for another kind of sharing, between the input embedding and the output layer of a language model. Because the block is the same at every **iteration**, the number of iterations $K$ can be chosen anew at each forward pass.

In `src/dllabs/recursive/thinker.py` (`Thinker`) the block is two 1-D convolutions with a residual connection, $h_{k+1} = h_k + F_\theta([h_k, x])$, and the input $x$ is given again at every iteration (**recall**, in the terms of Bansal et al., 2022).

**Progressive loss** (Bansal et al., 2022). The plain loss runs all $K$ iterations and scores the final answer. The progressive loss runs the block a random number $k_1$ of iterations without gradient, detaches the state, runs a random number $k_2$ of further iterations with gradient, and scores the answer there. The block is thereby trained to improve whatever state it is handed, without relying on how many iterations came before. The lab's models combine the two losses with equal weights (`progressive_loss`).

The task of module M2 is **prefix parity** (a prefix-sums task, Schwarzschild et al., 2021): for a string of bits, output at every position whether the number of ones up to that position is odd. Bansal et al. call **overthinking** the loss of accuracy when a looped network runs for more iterations than needed.

The **Tiny Recursive Model** (TRM, Jolicoeur-Martineau, 2025) applies a small network recursively to refine a latent state and an answer, and is evaluated on puzzle benchmarks.

## Fixed points

A **fixed point** of a map $F$ is a state $h^*$ with $F(h^*) = h^*$: applying the map again changes nothing. Iterating $h_{k+1} = F(h_k)$ converges to a unique fixed point from any start if $F$ is a **contraction**, that is if $\lVert F(a) - F(b) \rVert \le c\, \lVert a - b \rVert$ for some $c < 1$ (Banach's fixed-point theorem). Without that property, iteration can converge, oscillate or drift away, depending on where it starts.

For a looped network, a fixed point is a state the block no longer changes. **Deep equilibrium models** (Bai, Kolter and Koltun, 2019) take the output to be the fixed point $h^* = F_\theta(h^*, x)$ itself, found by a root-finding method, and compute its gradient by **implicit differentiation** instead of backpropagating through the iterations:

$$\frac{\partial h^*}{\partial \theta} = \Big(I - \frac{\partial F_\theta}{\partial h}\Big|_{h^*}\Big)^{-1} \frac{\partial F_\theta}{\partial \theta}\Big|_{h^*}.$$

A **neural cellular automaton** (Mordvintsev et al., 2020) is another iterated map: every cell of a grid holds a vector, and at each **tick** every cell updates its vector by one small network that sees only its 3 x 3 neighbourhood (a convolution). The same rule is applied at every tick, so it is weight-tied across time; the lab's version is `src/dllabs/automata/neural_ca.py`. Its training (`train` in `src/dllabs/labs/parameterisation/grow.py`) backpropagates through the 32 to 48 ticks of a growth and clips the norm of the gradient to 1, the gradient norm clipping of Lecture 12.2.

## Names you will meet

| Name | One clause |
|---|---|
| Neural tangent kernel (Jacot et al., 2018) | the kernel that describes training of very wide networks by gradient descent |
| Random Fourier features (Tancik et al., 2020) | a sine-cosine encoding of the input coordinates with random frequencies |
| SIREN (Sitzmann et al., 2020) | a coordinate network with sine activations and a matching initialisation |
| Deep image prior (Ulyanov et al., 2018) | image restoration by fitting a randomly initialised convolutional network to one corrupted image |
| DeepSDF (Park et al., 2019) | a network that represents shapes by their signed distance functions |
| Implicit geometric regularisation (Gropp et al., 2020) | fitting signed distance functions from surface points with the eikonal regulariser |
| NeRF (Mildenhall et al., 2020) | a coordinate network from 3-D position and viewing direction to colour and density, fitted to photographs |
| 3D Gaussian splatting (Kerbl et al., 2023) | a scene stored as many 3-D Gaussians, rendered differentiably and fitted to photographs |
| Deep equilibrium models (Bai et al., 2019) | networks whose output is the fixed point of one block, trained by implicit differentiation |
| Deep thinking networks (Schwarzschild et al., 2021; Bansal et al., 2022) | looped networks that extrapolate to harder problems by running more iterations |
| Tiny Recursive Model (Jolicoeur-Martineau, 2025) | a small network applied recursively, reported on reasoning puzzles |
| Neural cellular automata (Mordvintsev et al., 2020) | a learned local update rule applied to every cell of a grid, again and again |

## Further reading

- Rahaman, Baratin, Arpit, Draxler, Lin, Hamprecht, Bengio and Courville (2019). "On the Spectral Bias of Neural Networks."
- Basri, Jacobs, Kasten and Kritchman (2019). "The Convergence Rate of Neural Networks for Learned Functions of Different Frequencies."
- Chizat, Oyallon and Bach (2019). "On Lazy Training in Differentiable Programming."
- Jacot, Gabriel and Hongler (2018). "Neural Tangent Kernel: Convergence and Generalization in Neural Networks."
- Tancik, Srinivasan, Mildenhall, Fridovich-Keil, Raghavan, Singhal, Ramamoorthi, Barron and Ng (2020). "Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains."
- Sitzmann, Martel, Bergman, Lindell and Wetzstein (2020). "Implicit Neural Representations with Periodic Activation Functions."
- Ulyanov, Vedaldi and Lempitsky (2018). "Deep Image Prior."
- Gropp, Yariv, Haim, Atzmon and Lipman (2020). "Implicit Geometric Regularization for Learning Shapes."
- Bansal, Schwarzschild, Borgnia, Emam, Huang, Goldblum and Goldstein (2022). "End-to-end Algorithm Synthesis with Recurrent Networks: Logical Extrapolation Without Overthinking."
- Jolicoeur-Martineau (2025). "Less is More: Recursive Reasoning with Tiny Networks."
