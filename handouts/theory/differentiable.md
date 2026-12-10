# Differentiate the program: theory

## In the lectures

- Lecture 3.5, *Gradient descent*, with Lecture 3 notes §5.2 *Behavior*: gradient descent, and why its result depends on where it starts when the loss has several minima, which Part 1 meets on a bouncing ball.
- Lecture 3.6, *Back-propagation*, with Lecture 3 notes, §6.2 *The chain rule*: the derivative of a composition is the product of the Jacobians of its parts, which the derivation applies to 200 steps of a simulation.
- Lecture 4.1, *DAG networks*, and Lecture 4.2, *Autograd*: autograd records any program of tensor operations as a graph and differentiates it, a simulator or a renderer as well as a network; the slide *Higher-order derivatives* (`create_graph=True`, and the paragraph of that name in Lecture 4 notes §2.4 *Controlling the graph*) is what the physics-informed loss of Part 4 needs.
- Lecture 5.4, *L2 and L1 penalties*, with Lecture 2 notes §3.2 *A Bayesian reading of regularization*: a penalty added to the loss is a prior on the parameters, the reading of the smoothness term of Part 3.
- Lecture 5.7, *Writing an autograd function*: `gradcheck` compares a backward pass with finite differences, the comparison Part 1 makes on a bounce.
- Lecture 6 notes, §1.7 *The price of depth: the gradient*: a gradient that passes through many layers can vanish or explode; a simulation unrolled over many steps is a deep network of the same kind.
- Lecture 7.3, *Denoising autoencoders*, with its parts on Noise2Noise and super-resolution: restoring a degraded signal with a network trained on many examples. The inverse problems of this lab are solved without a training set, by fitting the parameters of a program to one observation.
- Lecture 9.4, *Optimizing inputs*, slide *Optimizing the image with autograd*: the weights of the network are fixed and the input is the parameter, fitted by Adam, with a penalty that acts as a prior. An inverse problem in this lab has the same shape, with a program in place of the network.
- Lecture 12.1, *Recurrent neural networks*, slides *A recurrent state* and *Backpropagation through time*, with Lecture 12 notes §3.2 *Backpropagation through time*: one step $\Phi$ with the same parameters at every step, unrolled into an ordinary graph of tensor operations that autograd differentiates as usual.

What this lab adds: programs that are not networks (simulators, renderers, a synthesiser) as the thing to differentiate; inverse problems solved by gradient descent through them, which Lecture 9.4 does for the input of a fixed network; and the cases where the gradient of the program is not the slope you care about (bounces, chaos).

| In the lectures | In this lab |
|---|---|
| $s^{(l)}$, the pre-activations of layer $l$ (lecture 3) | $s_k$, the state of the simulation after step $k$ |
| $J_f$, and the transposed Jacobian $[\partial \phi / \partial x] = J_\phi^\top$ in the backward pass (lecture 4) | $J_k = \partial s_{k+1} / \partial s_k$, not transposed; the gradient is a row vector multiplied from the left |
| Parameters $w$, $b$ | $\theta$, every unknown of the program |
| $h_t = \Phi(x_t, h_{t-1}; w)$, recurrent state $h$, steps $t = 1, \dots, T$, with $T$ the number of steps (lecture 12.1) | $s_{k+1} = \Phi(s_k; \theta)$, state $s$, steps $k = 0, \dots, N - 1$, no input sequence; $t$ and $T = N \Delta t$ are physical time |
| $\xi$, the standard deviation of a Gaussian prior (lecture 2 notes) | $\lambda$, the weight of the regulariser; $\sigma$ is the measurement noise |

## Differentiable programming

A program computes an output $y = F(\theta)$ from some parameters $\theta$ by a sequence of elementary operations. If every operation has a derivative, the chain rule gives the derivative of the whole program, and automatic differentiation (autograd, Lecture 4.2) computes it for you. *Differentiable programming* means writing programs, not only networks, out of differentiable operations so that gradient descent can adjust any number that goes into them.

In this lab the program is a physics simulator (`dllabs/inverse/physics.py`, `dllabs/inverse/pendulum.py`), a renderer (`dllabs/inverse/render.py`) or a sound synthesiser (`dllabs/inverse/synth.py`). None of them contains a network, but PyTorch differentiates them in the same way: the parameters are tensors with `requires_grad=True`, the program builds a computation graph, and `loss.backward()` fills in $\partial L / \partial \theta$.

A network is one particular differentiable program, and what you know about training it (Adam, the learning rate, initialisation, local minima) carries over. Lecture 9.4 already used a network as a fixed program and optimised its input.

## Inverse problems

A *forward problem* computes the effects from the causes: given the launch velocity, where does the ball land? An *inverse problem* goes the other way: given an observation $y_{\text{obs}}$, find the parameters $\theta$ that produced it. With a forward model $F$ (here, the program), the usual approach is to minimise a mismatch between the simulated and the observed data:

$$\theta^\star = \arg\min_\theta \; L(\theta), \qquad L(\theta) = \lVert F(\theta) - y_{\text{obs}} \rVert^2 .$$

This is also called *analysis by synthesis*: synthesise an observation from a guess, compare it with the real one, and correct the guess. Gradient descent needs $\nabla_\theta L$, which requires differentiating through $F$.

The unknown $\theta$ can be an input of the program (a launch velocity, the initial angle of a pendulum), a constant inside it (the gravitational acceleration $g$, a drag coefficient $c$), or a whole function represented by many parameters (a picture, a density, the amplitudes of a sound over time).

## Simulators and the Euler method

A simulator integrates a differential equation in time. For a thrown ball with position $\mathbf{p}$ and velocity $\mathbf{v}$ in the plane, with $y$ pointing up,

$$\frac{d\mathbf{p}}{dt} = \mathbf{v}, \qquad \frac{d\mathbf{v}}{dt} = \mathbf{a}(\mathbf{v}) = -g\,\hat{\mathbf{y}} - c\,\mathbf{v}\,\lVert \mathbf{v} \rVert ,$$

where $g$ is the gravitational acceleration, $\hat{\mathbf{y}} = (0, 1)$ the upward unit vector, and $c \ge 0$ the coefficient of quadratic air drag (`drag` in the code).

The *Euler method* replaces the derivatives by differences over a small time step $\Delta t$ (`dt`, 0.01 s here). The code uses the variant that updates the velocity first and then moves the position with the new velocity (semi-implicit, or symplectic, Euler):

$$\mathbf{v}_{k+1} = \mathbf{v}_k + \Delta t\, \mathbf{a}(\mathbf{v}_k), \qquad \mathbf{p}_{k+1} = \mathbf{p}_k + \Delta t\, \mathbf{v}_{k+1} .$$

After $N$ steps the simulated time is $T = N \Delta t$; with 200 steps of 0.01 s, $T = 2$ s. The error of the Euler method shrinks in proportion to $\Delta t$ (a first-order method). The double pendulum of module M5 uses the classical fourth-order Runge-Kutta method, which evaluates the derivative four times per step and has an error that shrinks like $\Delta t^4$. Both are loops of ordinary tensor arithmetic, so both can be differentiated. The state-space models of Lecture 15.3 (*The return of recurrence*; Lecture 15 notes §3.3 *State-space models*) also start from a differential equation, $h'(t) = Ah(t) + Bx(t)$, and turn it into a step-by-step recurrence; because that equation is linear, they use its exact solution over a step $\Delta$ instead of the Euler method.

## Backpropagation through an unrolled simulation

Write the state after step $k$ as $s_k = (\mathbf{p}_k, \mathbf{v}_k)$ and one step as $s_{k+1} = \Phi(s_k; \theta)$. Running the loop $N$ times *unrolls* the simulation into a computation graph of $N$ copies of $\Phi$. The loss depends on the final state, $L = \ell(s_N)$; in Part 1 it is the miss distance $\lVert \mathbf{p}_N - \mathbf{p}^\star \rVert$ to the target $\mathbf{p}^\star$ (the code minimises its square).

By the chain rule, the gradient with respect to the initial state is

$$\frac{\partial L}{\partial s_0} = \frac{\partial \ell}{\partial s_N}\; J_{N-1} J_{N-2} \cdots J_0, \qquad J_k = \frac{\partial s_{k+1}}{\partial s_k},$$

and the gradient with respect to a constant $\theta$ that enters every step is a sum over the steps,

$$\frac{\partial L}{\partial \theta} = \sum_{k=0}^{N-1} \frac{\partial \ell}{\partial s_N}\, J_{N-1} \cdots J_{k+1}\, \frac{\partial \Phi}{\partial \theta}(s_k; \theta).$$

Reverse-mode automatic differentiation evaluates these products from the left, one step at a time backwards, the procedure called *backpropagation through time* (Lecture 12.1). It costs about as much as one more run of the simulator, whatever the number of parameters, but it stores the state of every step, so memory grows with $N$. Forward-mode differentiation (`torch.func.jvp`, used in module M5) propagates a derivative alongside the simulation instead; it is cheaper in memory and suits a single input parameter.

![An unrolled simulation drawn as a chain of states s_0 to s_N joined by copies of the step Phi, with the constants theta entering every step, the loss at the end, and the backward pass running from the loss to s_0 through one Jacobian per step.](figures/differentiable-unrolled.svg)

*The forward pass runs left to right; the backward pass runs right to left and multiplies one Jacobian $J_k$ per step.*

## Products of Jacobians

The factor $J_{N-1} \cdots J_0$ above is a product of $N$ matrices, one per step. For a scalar state each $J_k$ is a number. The derivation at the end of the handout asks you to compute $J_k$ for the ball with drag, and what happens to the product of 200 of them.

## Non-convex losses and multiple initialisations

A loss is *convex* if the segment between any two points of its graph lies on or above the graph; a convex loss has no local minima other than its global minimum. The loss of an inverse problem through a nonlinear program is usually *non-convex*: it can have several local minima, and gradient descent ends in the minimum whose *basin of attraction* (the set of starting points that flow to it) contains its initialisation.

The handout plots the loss along one parameter, with the others fixed (`landscape.png`): a one-dimensional slice of the *loss landscape*. A local minimum of such a slice appears as a valley. The slice shows only one direction, so it can show valleys that are not minima in the full parameter space, and the number of valleys counted on a sampled curve depends on the sampling.

The simplest defence against local minima is *multi-start* optimisation (random restarts): run gradient descent from many initialisations and keep the best result (`--starts N`). Other remedies are a global search over the parameters and a reformulation of the problem.

## Bounces and the coefficient of restitution

A ball that hits the floor with vertical velocity $v_y^- < 0$ leaves it with

$$v_y^+ = -e\, v_y^- ,$$

where $e \in [0, 1]$ is the *coefficient of restitution* (`--bounce`): $e = 1$ is a perfectly elastic bounce, $e = 0$ a ball that stops on the floor. The horizontal velocity is unchanged in this model.

A simulator with a fixed time step has to decide in which step the contact happens. `simulate` checks at the end of each step whether the ball is below the floor and, if so, reflects its height and its vertical velocity there, so the moment of impact is always the end of a step. *Event detection* (`simulate_with_impact_time`) instead solves for the time $t^\star$ within the step at which the height crosses zero, applies the bounce there, and moves the ball for the rest of the step. With the acceleration $a_y$ held constant during the step, $t^\star$ is a root of $y + t\, v_y + t^2 a_y = 0$ (the code's update: velocity first, then position), a differentiable function of the state. DiffTaichi (Hu et al., 2020) computes the time of impact in the same way.

## Differentiable almost everywhere

A function is *differentiable almost everywhere* if the points where it has no derivative form a set of measure zero: isolated points on a line, curves in a plane. ReLU is the familiar example; autograd assigns it a derivative at 0 by convention and nobody notices. Comparisons and branches (`if y < 0`, `torch.where`) are also differentiable almost everywhere: away from the boundary, a small change of the input does not change which branch is taken, and the derivative is that of the branch.

The derivative almost everywhere is not always the slope of the overall function. Take the step function $H(x - \theta)$, which is 1 when $x > \theta$ and 0 otherwise. For every fixed $x \ne \theta$, $\partial H / \partial \theta = 0$. Yet the area $A(\theta) = \int_0^1 H(x - \theta)\, dx = 1 - \theta$ (for $0 \le \theta \le 1$) has slope $-1$. The change comes entirely from the *position of the discontinuity* moving with $\theta$, which pointwise derivatives do not see.

## Finite differences and automatic differentiation

A *finite difference* estimates a derivative from evaluations of the function. The central difference is

$$f'(\theta) \approx \frac{f(\theta + h) - f(\theta - h)}{2h},$$

with an error of order $h^2$ for a smooth $f$. Two things limit it. If $h$ is large, it measures the average slope of $f$ over $[\theta - h, \theta + h]$, which can differ from the slope at $\theta$ when $f$ varies quickly. If $h$ is small, rounding errors in $f$ of size $\varepsilon\,|f|$ ($\varepsilon \approx 10^{-7}$ in float32, $10^{-16}$ in float64) are divided by $2h$. Each partial derivative costs two evaluations, so a gradient over $n$ parameters costs $2n$ runs.

*Automatic differentiation* applies the chain rule to the operations actually executed. It is exact up to rounding, and in reverse mode it gives the whole gradient for about the cost of one more run. It differentiates the program as written: if the program is not a faithful model of the physics (a fixed time step, a discrete choice), the gradient is that of the program.

Comparing a gradient with a finite difference (*gradient checking*, `torch.autograd.gradcheck` in Lecture 5.7) is a standard test of autograd code, and the lab uses it to ask whether the gradient of a program is the slope of the curve you care about.

## Chaos and sensitivity to initial conditions

A deterministic system is *chaotic* when trajectories that start arbitrarily close together separate quickly and soon become unrelated: *sensitive dependence on initial conditions*. The double pendulum, the weather and turbulent flows are chaotic for some initial conditions and regular for others. The doubling map $x \mapsto 2x \bmod 1$ of module M5 is the simplest example to compute by hand.

For an inverse problem the relevant quantity is the derivative of the final state with respect to the initial one, the product of Jacobians [above](#products-of-jacobians). Two remedies proposed for fitting chaotic systems are to grow the time horizon gradually, a form of [continuation](#continuation-and-annealing), and *multiple shooting*, which splits the trajectory into short pieces whose initial states are also unknowns.

## Differentiable rendering with 2D Gaussians

A *renderer* turns a scene representation into an image; a *differentiable renderer* also gives the derivative of every pixel with respect to the scene's parameters. Part 2 represents a picture as a sum of $n$ two-dimensional Gaussians (the handout's "blobs"). Gaussian $i$ has a centre $\boldsymbol{\mu}_i \in \mathbb{R}^2$, two widths $\sigma_{i,1}, \sigma_{i,2} > 0$ (standard deviations along its own axes), an angle $\phi_i$ and a brightness $b_i$: six parameters. The brightness of the picture at a point $\mathbf{x}$ is

$$I(\mathbf{x}) = \sum_{i=1}^n b_i \exp\!\Big(-\tfrac12 (\mathbf{x} - \boldsymbol{\mu}_i)^\top \Sigma_i^{-1} (\mathbf{x} - \boldsymbol{\mu}_i)\Big), \qquad \Sigma_i = R(\phi_i) \begin{pmatrix} \sigma_{i,1}^2 & 0 \\ 0 & \sigma_{i,2}^2 \end{pmatrix} R(\phi_i)^\top ,$$

with $R(\phi)$ the rotation matrix by the angle $\phi$. The code (`Blobs.forward`) computes the same thing by expressing $\mathbf{x} - \boldsymbol{\mu}_i$ in each Gaussian's own axes. It stores $\log \sigma$ instead of $\sigma$, so that the widths stay positive whatever gradient descent does: a reparameterisation that turns a constrained parameter into an unconstrained one. The image is evaluated on a $64 \times 64$ grid of points in $[-1, 1]^2$ and compared with the target by the mean squared error.

Every pixel is a smooth function of every parameter, so a Gaussian far from where it should be still receives a gradient, as long as its tails reach the pixels that matter. Once fitted, the picture is a list of parameters, which can be rendered on any grid. Such a representation is called *explicit* (the parameters are the primitives themselves), as opposed to the *implicit* representation of a coordinate network (lab on parameterisation).

## Gaussian splatting and radiance fields

*3D Gaussian splatting* (Kerbl et al., 2023) represents a scene by millions of Gaussians in three dimensions, each with a position, a covariance, an opacity and a colour that may depend on the viewing direction. To render a view, each Gaussian is projected onto the image plane (giving a 2D Gaussian, as in Part 2), the projected Gaussians are sorted by depth, and their colours are blended from front to back with *alpha compositing*:

$$C = \sum_{i} c_i\, \alpha_i \prod_{j < i} (1 - \alpha_j),$$

where $\alpha_i$ is the opacity of Gaussian $i$ at the pixel, so that nearer Gaussians hide farther ones. The parameters are fitted by gradient descent to photographs taken from known camera positions, and Gaussians are added and removed during fitting (*adaptive density control*).

A *neural radiance field* (NeRF, Mildenhall et al., 2020) represents the same kind of scene by a network that maps a point in space and a viewing direction to a density and a colour. A pixel is rendered by accumulating colour weighted by density along the camera ray (*volume rendering*), and the network is trained so that rendered pixels match the photographs. Part 3 is a two-dimensional relative without colours, directions or occlusion.

## PSNR

The *peak signal-to-noise ratio* measures how close a reconstruction $\hat{x}$ is to the truth $x$, in decibels:

$$\mathrm{PSNR} = 10 \log_{10} \frac{\text{MAX}^2}{\mathrm{MSE}}, \qquad \mathrm{MSE} = \frac{1}{P} \sum_{p=1}^{P} (\hat{x}_p - x_p)^2 ,$$

where MAX is the largest possible pixel value and $P$ the number of pixels. The course uses pixel values in $[0, 1]$, so $\text{MAX} = 1$ and $\mathrm{PSNR} = 10 \log_{10}(1/\mathrm{MSE})$ (`dllabs.fields.signals.psnr`). Higher is better: every 10 dB more is an MSE ten times smaller, and 3 dB about a factor of two. In Part 3 the same formula is applied to densities, which are not limited to $[0, 1]$, so there it is a convenient scale for the MSE and not a standard image-quality figure.

## Computed tomography and the Radon transform

*Computed tomography* (CT) reconstructs a cross-section of a body from X-ray measurements taken from many directions. An X-ray passing through matter of attenuation (density) $f(\mathbf{x})$ is weakened according to the Beer-Lambert law, $I = I_0 \exp\!\big(-\int f\, ds\big)$, so $-\log(I / I_0)$ is the integral of $f$ along the ray. The measurement for one direction is a *projection*: one line integral per position $s$ on the detector,

$$p_\theta(s) = \int f\big(s\, \mathbf{n}_\theta + t\, \mathbf{n}_\theta^\perp\big)\, dt, \qquad \mathbf{n}_\theta = (\cos\theta, \sin\theta), \quad \mathbf{n}_\theta^\perp = (-\sin\theta, \cos\theta).$$

The map from $f$ to all its projections $p_\theta(s)$ is the *Radon transform*, and the projections arranged as an image with $\theta$ and $s$ as axes form the *sinogram*. The function `shadows` in `render.py` computes $p_\theta(s)$ for 48 detector positions by summing $f$ at 48 points along each ray (a Riemann sum), with angles $\theta_k = k\pi/K$ for $K$ views. A projection at $\theta + \pi$ is the mirror image of the one at $\theta$, so directions spread over 180 degrees cover all of them.

![A density made of an ellipse and a small brighter disc, crossed by parallel rays for two angles, and the two projections, the line integrals along those rays plotted against the detector position.](figures/differentiable-radon.svg)

*Each point of a projection is the sum of the density along one ray; the bump from the bright disc sits at a different detector position for each angle.*

Classical CT inverts the Radon transform by *filtered back-projection*, which needs many angles. The lab instead treats the reconstruction as an inverse problem: represent $f$ with parameters, compute its projections with the same differentiable procedure, and minimise the squared difference to the measured ones.

## Ill-posed problems and regularisation

A problem is *well-posed* (Hadamard) if a solution exists, is unique and depends continuously on the data, and *ill-posed* otherwise. Failing uniqueness is common: if the forward map is linear, $F(\theta) = A\theta$, any vector $n$ in the *null space* of $A$ ($An = 0$) can be added to a solution without changing the observation, so the data cannot decide between $\theta$ and $\theta + n$.

When the data leave the answer open, something else decides it. *Regularisation* makes that choice explicit by adding a *regulariser* $R(\theta)$ to the loss:

$$L(\theta) = \lVert F(\theta) - y_{\text{obs}} \rVert^2 + \lambda\, R(\theta),$$

with a weight $\lambda > 0$. Among parameters that fit the data about equally well, those with a small $R$ win. Familiar examples are the L2 penalty ($R = \lVert \theta \rVert^2$; with plain gradient descent it acts as weight decay) and, for images, *total variation*: the sum of absolute differences between neighbouring pixels,

$$R_{\text{TV}}(f) = \sum_{i,j} |f_{i+1,j} - f_{i,j}| + |f_{i,j+1} - f_{i,j}| ,$$

which is small for images made of flat regions with sharp edges. `--smooth W` adds $W$ times the mean of these differences on a $64 \times 64$ grid. In probabilistic terms, a regulariser corresponds to a *prior*: minimising the loss above is maximum a posteriori estimation with a prior proportional to $\exp(-\lambda R(\theta)/2\sigma^2)$ for Gaussian measurement noise of variance $\sigma^2$, the reading Lecture 2 notes §3.2 give for the L2 penalty. Lecture 9.4 regularises an optimised image in the same spirit, with a penalty on its edge energy at several scales.

A choice can also be made *implicitly*, by the representation of the unknown (a grid of free values, a coordinate network, a set of Gaussians), by its initialisation and by the optimiser. Together these are the representation's prior, the idea behind the deep image prior seen in the lab on parameterisation.

## Representations of an unknown function

- A *grid of free values*, one parameter per grid point, read between the points by *bilinear interpolation* (`PixelGrid`, which uses `grid_sample`). Each parameter affects only the pixels next to it.
- A *coordinate network*, also called an *implicit neural representation*: a small multilayer perceptron that maps coordinates $(x, y)$ to a value, often with [Fourier features](#spectral-bias-and-fourier-features) at its input. Every weight affects the whole function.
- *Explicit primitives* such as the [2D Gaussians](#differentiable-rendering-with-2d-gaussians) of Part 2.

A density cannot be negative, so the lab passes the output through softplus, $\log(1 + e^z)$, which is positive and differentiable. The same three options exist in 3D reconstruction: voxel grids (Plenoxels, Fridovich-Keil et al., 2022), networks (NeRF) and Gaussians (splatting).

## Physics-informed neural networks

A *physics-informed neural network* (PINN; Raissi, Perdikaris and Karniadakis, 2019) represents the solution of a differential equation by a network and trains it to satisfy the equation. For the harmonic oscillator of Part 4,

$$u''(t) = -w^2 u(t), \qquad u(0) = 1, \quad u'(0) = 0,$$

the network $u_\theta(t)$ takes the time $t$ and returns the position. Here $w$ is the angular frequency; with `--swings N` the code sets $w = 2\pi N$, so the exact solution, $\cos(wt)$, makes $N$ full oscillations on $[0, 1]$. The two conditions at $t = 0$ are the *initial conditions*. The loss has a *residual* term, which measures the violation of the equation at $M$ *collocation points* $t_m$ (here 256 times drawn uniformly at random at every step), and an initial-condition term:

$$L(\theta) = \frac{1}{M} \sum_{m=1}^{M} \frac{\big(u_\theta''(t_m) + w^2 u_\theta(t_m)\big)^2}{w^4} + \big(u_\theta(0) - 1\big)^2 + \Big(\frac{u_\theta'(0)}{w}\Big)^2 .$$

The divisions by $w^4$ and $w$ give all terms the size of $u^2$, so that changing $w$ does not change their balance (`pinn.py`). With `--measurements M` a third term, the mean squared error against measured values of the true motion, is added.

The derivatives $u_\theta'$ and $u_\theta''$ are taken with respect to the network's *input* $t$, not its weights, by calling `torch.autograd.grad` with `create_graph=True` (Lecture 4.2, slide *Higher-order derivatives*), so that the result can itself be differentiated with respect to the weights during training. The network must therefore be twice differentiable in $t$: a ReLU network has $u'' = 0$ almost everywhere, which is why PINNs use smooth activations such as tanh, sine or, in this lab, SiLU ($z \cdot \operatorname{sigmoid}(z)$, `dllabs/models/mlp.py`).

A PINN needs no solved examples, only the equation; with measured data in the loss it can also estimate a constant of the equation (an inverse problem).

PINNs fail in a known way when the solution changes quickly over a long interval. Krishnapriyan et al. (2021) trace it to optimisation rather than capacity and propose curriculum regularisation and sequence-to-sequence training. Wang, Sankaran and Perdikaris (2022) call it a failure of causality: the residual is minimised everywhere at once, before the initial conditions have been carried forward in time, and their remedy, *causal training* (time-marching), weights later times only once earlier ones are fitted. Spectral bias is a second, separate explanation.

## Spectral bias and Fourier features

From the lab on parameterisation: *spectral bias* (Rahaman et al., 2019) is the tendency of a multilayer perceptron fed raw coordinates to fit the slowly varying, low-frequency components of a target first, and the fast, high-frequency ones only much later in training.

*Fourier features* (Tancik et al., 2020) map the input through fixed sines and cosines before the network:

$$\gamma(\mathbf{p}) = \big[\sin(\mathbf{b}_1 \cdot \mathbf{p}), \cos(\mathbf{b}_1 \cdot \mathbf{p}), \ldots, \sin(\mathbf{b}_m \cdot \mathbf{p}), \cos(\mathbf{b}_m \cdot \mathbf{p})\big],$$

with directions $\mathbf{b}_j$ drawn once from a normal distribution of standard deviation `scale` and then fixed (`FourierFeatures` in `dllabs/fields/encodings.py`, $m = 64$). The Segment Anything supplement to Lecture 7 (§2.3 *Prompt encoder*) shows the same encoding at work: SAM encodes the position of a clicked point with it, writing it as $\sin\big(2\pi B(2p - 1)\big)$ and $\cos\big(2\pi B(2p - 1)\big)$ for $p \in [0, 1]^2$ and a fixed random Gaussian matrix $B$. A large scale gives the network fast-varying functions of its input to build with; a small one gives slow ones. Part 3's coordinate network uses them, and Part 4 compares a network with and without them.

## Continuation and annealing

*Continuation* solves an optimisation problem through a sequence of related ones: a parameter changes the problem from a smoothed or shortened version to the one you want, and each problem starts from the solution of the previous one. The growing time horizon of module M5 is an instance. In machine learning the idea also appears as a *curriculum* (easy examples first), and it is often called *annealing* when a smoothing parameter is lowered during training.

Module M2 applies it to the edge of a pen stroke. The program renders a stroke with a *soft edge*: a pixel at distance $d$ from the stroke, whose half-width is $r$, receives ink

$$\text{ink} = \operatorname{sigmoid}\!\Big(\frac{r - d}{s}\Big),$$

with softness $s$ (`--softness`); several strokes are combined as $1 - \prod_k (1 - \text{ink}_k)$, so a pixel is inked if any stroke inks it. As $s \to 0$ the sigmoid becomes a step function and the edge becomes hard. `--sharpen` lowers $s$ linearly from 0.09 to 0.01 during fitting. Soft Rasterizer (Liu et al., 2019) uses the same kind of sigmoid edge for triangles, with the squared distance.

Strokes are straight segments (two end points, 4 parameters) or *quadratic Bézier curves*, defined by a start point $P_0$, a control point $P_1$ and an end point $P_2$:

$$B(t) = (1-t)^2 P_0 + 2t(1-t) P_1 + t^2 P_2, \qquad t \in [0, 1].$$

The curve starts at $P_0$, ends at $P_2$ and is pulled towards $P_1$, which it does not in general pass through. Fonts and vector drawing formats such as SVG use these curves (and cubic ones), which is why the result can be saved as `drawing.svg`.

## Harmonics, amplitudes and phases

A note played by an instrument is, to a good approximation, a sum of sine waves at a *fundamental frequency* $f_0$ (the pitch) and at its integer multiples, the *harmonics*. The synthesiser of module M1 computes, at sample $n$ with sampling rate $f_s$,

$$x[n] = \sum_{k=1}^{K} A_k[n] \sin\big(k\, \varphi[n] + \phi_k\big), \qquad \varphi[n] = \frac{2\pi}{f_s} \sum_{m \le n} f_0[m],$$

where $A_k[n]$ is the *amplitude* (loudness) of harmonic $k$ at that moment, $\varphi[n]$ the accumulated phase of the fundamental, and $\phi_k$ a constant *phase offset*: where in its cycle harmonic $k$ starts. The *timbre* of the instrument is mostly the pattern of amplitudes over the harmonics and over time. The phase offsets of steady harmonics are, to a first approximation, inaudible.

Two ways to compare sounds appear in the module. The *waveform* distance is the mean squared difference sample by sample. A *spectrogram* is the magnitude of the short-time Fourier transform: the sound is cut into short overlapping windows and the energy at each frequency is measured in each window, discarding the phase. Comparing spectrograms, possibly at several window sizes (a multi-scale spectral loss), is the comparison used by *differentiable digital signal processing* (DDSP; Engel et al., 2020), which keeps a classical synthesiser in the program and learns only its controls.

## Names you will meet

| Name | In one clause |
|---|---|
| Adjoint method | Computes the gradient of a simulation by solving a second equation backwards in time, instead of storing every step |
| Neural ODE (Chen et al., 2018) | A network that defines the derivative of a state, integrated by an ODE solver and trained through it |
| Multiple shooting | Splits a long trajectory into short pieces whose initial states are fitted too, with penalties that join them up |
| DiffTaichi (Hu et al., 2020) | A programming language for differentiable physical simulation |
| Brax (Freeman et al., 2021) | A differentiable rigid-body physics engine for robotics, written in JAX |
| Plenoxels (Fridovich-Keil et al., 2022) | A radiance field stored as a sparse voxel grid with a total-variation regulariser, without a network |
| Differentiable vector graphics (Li et al., 2020) | A differentiable rasteriser for curves and shapes, used to fit vector drawings to images |
| Fourier neural operator (Li et al., 2021) | A network that maps a function to a function, for example an initial condition to the solution of a PDE |
| DeepONet (Lu et al., 2021) | Another neural operator, built from one network for the input function and one for the query point |
| Kolmogorov-Arnold network (Liu et al., 2024) | A network whose edges carry learned one-dimensional functions in place of weights and fixed activations |
| Flow matching | A generative model trained to predict the velocity that carries noise to data along straight lines (module M4; see the lab on transport) |

## Further reading

- Baydin, Pearlmutter, Radul and Siskind (2018). *Automatic differentiation in machine learning: a survey.* Journal of Machine Learning Research.
- Hu, Anderson, Li, Sun, Carr, Ragan-Kelley and Durand (2020). *DiffTaichi: Differentiable programming for physical simulation.* ICLR.
- Kerbl, Kopanas, Leimkühler and Drettakis (2023). *3D Gaussian splatting for real-time radiance field rendering.* ACM Transactions on Graphics.
- Mildenhall, Srinivasan, Tancik, Barron, Ramamoorthi and Ng (2020). *NeRF: Representing scenes as neural radiance fields for view synthesis.* ECCV.
- Krishnapriyan, Gholami, Zhe, Kirby and Mahoney (2021). *Characterizing possible failure modes in physics-informed neural networks.* NeurIPS. arXiv 2109.01050.
- Wang, Sankaran and Perdikaris (2022). *Respecting causality is all you need for training physics-informed neural networks.* arXiv 2203.07404.
- Raissi, Perdikaris and Karniadakis (2019). *Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations.* Journal of Computational Physics.
- Tancik, Srinivasan, Mildenhall, Fridovich-Keil, Raghavan, Singhal, Ramamoorthi, Barron and Ng (2020). *Fourier features let networks learn high frequency functions in low dimensional domains.* NeurIPS.
- Engel, Hantrakul, Gu and Roberts (2020). *DDSP: Differentiable digital signal processing.* ICLR.
- Thuerey, Holl, Mueller, Schnell, Trost and Um (2021). *Physics-based Deep Learning.* Online book (physicsbaseddeeplearning.org).
