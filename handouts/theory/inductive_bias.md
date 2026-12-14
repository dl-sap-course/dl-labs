# Inductive bias: theory

This note gives the background for the lab: what an inductive bias is, the three separate questions of approximation, optimisation and generalisation, and the parts of a convolutional network that carry its assumptions about images (convolution, weight sharing, pooling, padding). The last sections cover the models of the optional modules. Most of it recalls the lectures on fundamentals and on convolutional networks.

## In the lectures

- Lecture 2.2, *Over and under fitting* (part 3, *Over- and under-fitting: polynomials*): capacity, and the two ways of controlling it (a smaller set of functions, or a preference among them).
- Lecture 3.3, *Linear separability and feature design*: good features are invariant to perturbations known to leave the prediction unchanged, which lowers the capacity with the same or a better bias; the example is a radially symmetric task given only the radius.
- Lecture 3.4, *Multi-Layer Perceptrons* (part 2, *Universal approximation*), and Lecture 3 notes, §4.2 *Universal approximation*: a sum of ReLUs approximates any continuous function, and what the theorem does not say.
- Lecture 4.1, *DAG networks*, and Lecture 4 notes, §1.7 *Weight sharing and Siamese networks*: weight sharing, the same parameters used in several places, with the gradients of all the uses summed; convolutions as its largest instance.
- Lecture 4.4, *Convolutions*, and its part 2, *Padding, stride, and dilation* (Lecture 4 notes, §4.2 *1d convolution* to §4.5 *Padding, stride and dilation*): the convolutional layer, its parameter count, the receptive field, and the slide *What convolutions preserve*.
- Lecture 4.5, *Pooling* (Lecture 4 notes, §5 *Pooling*): max pooling and its pseudo-invariance to small local translations.
- Lecture 4 notes, Exercise 8 (*Equivariance and invariance*): the same question as this lab's derivation, on a periodic signal, with max pooling and a final global max pooling. Exercise 9 (*Output sizes and receptive fields*) computes the receptive field through convolutions and pooling.
- Lecture 5.6, *Architecture choice and training protocol* (Lecture 5 notes, §6): capacity grows with layers, channels and receptive fields; prior knowledge of the scale of meaningful context sizes the filters; regularisation, data augmentation included, reduces capacity.
- Lecture 6.1, *Benefits of depth* (Lecture 6 notes, §1.2 *Counting linear pieces* to §1.5 *Shallow networks cannot follow the sawtooth*): counting the linear pieces of a ReLU network, a hand-designed sawtooth, and why a shallow network needs exponentially many units to follow it.
- Lecture 6.5, *Residual networks*, and Lecture 8.2, *Networks for image classification* (Lecture 8 notes, §2.2 *Fully convolutional networks*): global average pooling followed by one linear layer, which makes a network accept any input size.
- Lecture 8.2, *Networks for image classification*, slide *Data augmentation in AlexNet* (Lecture 8 notes, §2.1 *Standard convnets*), and Lecture 8.5, *DataLoader and neurosurgery*: random crops and flips as label-preserving transformations, applied on the fly.
- Lecture 12.1, *Recurrent neural networks*, part *Temporal convolutions*: a 1d convolutional network over a sequence, the kind of model used on MNIST-1D (module M6).
- Lecture 13.2, *Attention mechanisms*, slide *Permutation invariance and equivariance* (Lecture 13 notes, §4.3 *Invariance and equivariance*): attention is invariant to a permutation of its keys and values and equivariant to a permutation of its queries, the two properties of Part 4 for permutations in place of shifts (module M2).
- Lecture 13.3, *Transformer networks*, part *Vision transformers* (Lecture 13 notes, §9 *Transformers for vision*): the Vision Transformer, which cuts an image into patches, and its comparison with residual networks (module M4).

What this lab adds: the lectures show what a network can represent, what a convolution preserves and, in an exercise, when a network is exactly invariant to shifts; the lab measures whether training finds a function that exists, what a convolution's assumption is worth in training images, what it costs when the assumption is false, and which layer of a real classifier breaks the invariance. The lectures do not use the term "inductive bias". Circular padding is not in the lectures (Exercise 8 assumes circular boundaries without naming a padding mode), nor are the models and data of modules M1, M2, M5 and M6 (snake, FAN, Deep Sets, KAN, MNIST-1D).

| In the lectures | In this lab |
|---|---|
| universal approximation of $\psi$ on $[0, 1]^D$, with $K$ hidden units: $x \mapsto \omega \cdot \sigma(w x + b)$, $w \in \mathbb{R}^{K \times D}$, $b, \omega \in \mathbb{R}^K$ (lecture 3.4, lecture 3 notes §4.2) | $f$ on a closed bounded set $D \subset \mathbb{R}^d$, with $n$ units, rows $w_j$, biases $b_j$ and output weights $a_j$: $D$ is the domain here, $d$ the dimension |
| kernel $u$ of width $w$, indices from 1: $(x \circledast u)_i = \sum_{j=1}^{w} x_{i+j-1} u_j$ (lecture 4.4, lecture 4 notes §4.2) | filter $w$ of width $K$, indices from 0: $\mathrm{out}_i = \sum_{k=0}^{K-1} w_k\, x_{i+k}$ |
| $C$ input channels, $D$ output channels, kernel $h \times w$ (lecture 4.4) | $C_{\text{in}}$, $C_{\text{out}}$, filter $K \times K$ |
| $C$ classes, input dimension $D$ (lectures 2 and 3) | $K$ classes in the other labs; input dimension $d$ |
| shift $x'_k = x_{k-\tau}$, "away from the borders" (lecture 4 notes §4.3) | circular shift $S_t$, or a plain shift that fills with zeros |
| activation map, or feature map (lecture 4.4, slide *Vocabulary*) | feature map |
| "invariance in translation", the title of the motivating slide of lecture 4.4; the slide *What convolutions preserve* of the same lecture says equivariance | equivariance; invariance means that the output does not change at all |
| global **average** pooling (lectures 6.5 and 8.2) | global **max** pooling |
| permutation $\sigma$ of the rows of a matrix (lecture 13 notes §4.3) | renumbering the elements of a set (module M2) |

## Inductive bias

A finite training set is consistent with infinitely many functions: they all agree on the training points and differ everywhere else. To predict anything on new inputs, a learning method must prefer some of these functions to others. The **inductive bias** of a model is the set of assumptions, beyond the data, that decide which function it ends up with (Mitchell, 1980).

In a neural network the inductive bias comes from several places:

- the **architecture**, which fixes the set of functions the network can represent and how they are parameterised (a convolution assumes that nearby pixels belong together and that the same pattern can appear anywhere);
- the **initialisation and the optimiser**, which decide which of the many functions that fit the data training reaches;
- **regularisers** and **data augmentation**, which add preferences or examples explicitly.

This lab measures the inductive bias of the architecture: what an assumption is worth when it matches the data, and what it costs when it does not. The lectures make the same point without the term. Lecture 3.3, *Linear separability and feature design*, feeds a classifier a feature that is invariant to a symmetry of the task and gets better predictions with less capacity; lecture 4.4 motivates the convolution by the idea that a transformation meaningful at one location should be used everywhere; and lecture 5.6 advises using prior knowledge about the scale of meaningful context to size the filters.

## Approximation, optimisation and generalisation

The error of a trained model on new data can be split into three questions, which have different causes and different remedies.

- **Approximation.** Is there a setting of the parameters for which the model computes the target function, or something close to it? This depends only on the architecture and its size.
- **Optimisation.** Does training (gradient descent from a random initialisation, for a given number of steps) find such parameters? The loss of a network is not convex in its parameters, so gradient descent has no general guarantee of reaching the best parameters.
- **Generalisation.** Do the parameters found on the training set also give low error on new data from the same distribution? The gap between training error and test error is the generalisation gap.

A model can fail at any of the three, and a result that looks like one failure can be another. Comparing the training error with the test error, and both with what a known solution achieves, tells them apart.

## Universal approximation

The **universal approximation theorem** was proved by Cybenko (1989) for sigmoid activations, extended by Hornik (1991) to bounded non-constant activations, and by Leshno et al. (1993) to every continuous activation that is not a polynomial (ReLU included). In that form:

*Theorem.* Let $f$ be a continuous function on a closed and bounded set $D \subset \mathbb{R}^d$, and let $\varepsilon > 0$. Then there exist a number of units $n$ and weights $a_j, b_j \in \mathbb{R}$, $w_j \in \mathbb{R}^d$ such that the network with one hidden layer
$$g(x) = \sum_{j=1}^{n} a_j \, \sigma(w_j^\top x + b_j)$$
satisfies $|f(x) - g(x)| < \varepsilon$ for every $x \in D$.

Lecture 3 notes, §4.2 *Universal approximation*, prove the case of ReLU units on $[0, 1]^D$: first a sum of translated and scaled ReLUs on an interval, then the extension to $D$ inputs. See the table in [In the lectures](#in-the-lectures) for their symbols.

**ReLU networks are piecewise linear.** With one input $x$ and ReLU units $\sigma(u) = \max(0, u)$, each term $a_j \max(0, w_j x + b_j)$ is a straight line that bends once, at $x = -b_j / w_j$. A sum of $n$ such terms is a continuous curve made of straight pieces, with at most $n$ bends and so at most $n + 1$ pieces. A deeper network of ReLU units is also piecewise linear, and can have many more pieces per unit: lecture 6.1, *Benefits of depth*, bounds the number of pieces and builds a sawtooth whose pieces double with every layer.

## Mean squared error

For a regression task with predictions $\hat y_i = f(x_i)$ and targets $y_i$ on $N$ points, the **mean squared error (MSE)** is
$$\mathrm{MSE} = \frac{1}{N} \sum_{i=1}^{N} (\hat y_i - y_i)^2.$$
It is the usual loss for fitting a curve, and it is what the lab calls "the error" in Part 1. The best constant prediction under the MSE is the mean of the targets, $\bar y$, and its MSE is the variance of the targets, $\frac{1}{N}\sum_i (y_i - \bar y)^2$. Any useful model must do better than this baseline.

## Learning curves and sample efficiency

A **learning curve** plots the test performance of a model (here, accuracy on test images) against the number $n$ of training examples, with everything else fixed. Because $n$ is varied over orders of magnitude, the horizontal axis is usually logarithmic. Each point is the result of a separate training run, and runs with different seeds at the same $n$ show how much of a difference is noise.

A model is more **sample-efficient** than another if it needs fewer training examples to reach a given accuracy.

A learning curve only measures the effect of data if each model is trained long enough at every $n$. With a fixed number of steps, a larger training set is seen fewer times per example, and the curve then mixes the effect of data with the effect of training time.

## Convolution

A **convolutional layer** applies the same small filter at every position of its input. In one dimension, a filter $w$ of width $K$ applied to a signal $x$ gives
$$\mathrm{out}_i = \sum_{k=0}^{K-1} w_k \, x_{i + k},$$
the notation of the lab's derivation. (Strictly, this is a cross-correlation; deep learning libraries, PyTorch included, call it a convolution, and the difference is only the order of the filter's entries. Lecture 4 notes, §4.2 *1d convolution*, make the same remark.)

![A filter of three weights applied at two positions of an eight-number input, each output being the weighted sum of the three inputs under the window.](figures/inductive_bias-convolution.svg)

*The coloured arrows carry the same three weights at position 0 and at position 4: the filter is shared.*

For images with several channels, a layer with $C_{\text{in}}$ input channels and $C_{\text{out}}$ output channels has one filter of size $C_{\text{in}} \times K \times K$ for each output channel $c$, and a bias $b_c$:
$$\mathrm{out}_c[i, j] = b_c + \sum_{c'=1}^{C_{\text{in}}} \sum_{u=0}^{K-1} \sum_{v=0}^{K-1} w_{c, c'}[u, v] \; x_{c'}[i + u, j + v].$$
Each output channel is a **feature map** (lecture 4.4 calls it an activation map): it records how strongly the pattern of its filter is present at each position. The **receptive field** of a unit is the region of the input that can affect it; it grows with every convolution and every down-sampling layer stacked below the unit. The **stride** is the step between neighbouring positions at which the filter is applied; a stride of 2 halves the size of the output. Lecture 4.4, part 2, *Padding, stride, and dilation*, covers both, and Exercise 9 of the lecture 4 notes computes a receptive field through a stack of convolutions and poolings.

In PyTorch: `nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, padding_mode="zeros")`. The lab's models are in `src/dllabs/models/classifiers.py`.

## Weight sharing

A dense (fully connected) layer has a separate weight for every pair of input and output units, so its number of parameters grows with the size of the image. A convolutional layer uses the same filter weights at every position: this is **weight sharing**. Its number of parameters depends on the filter size and the numbers of channels, not on the size of the image. Lecture 4.1, *DAG networks*, introduces weight sharing in general: back-propagation sums the gradients of all the uses of a shared parameter. Two assumptions are built in. **Locality**: each output depends only on a small neighbourhood of the input. **Stationarity**: a pattern means the same thing wherever it appears, so the same detector can be used everywhere.

## Equivariance and invariance

Let $T$ be a transformation of the input, for example a shift of an image by a few pixels. Two properties describe how a function $f$ responds to it.

- $f$ is **equivariant** to $T$ if transforming the input transforms the output in a corresponding way: $f(T x) = T' f(x)$, where $T'$ is the matching transformation of the output. For a map from signals to signals of the same length, the natural $T'$ for a shift is the same shift: $f(S_t x) = S_t f(x)$, with $S_t$ defined below.
- $f$ is **invariant** to $T$ if transforming the input does not change the output at all: $f(T x) = f(x)$.

![A signal and its shifted copy; below them the output of an equivariant function, which moves by the same shift, and the output of an invariant function, one number that stays the same.](figures/inductive_bias-equivariance.svg)

*The dotted lines mark where the peaks are: the input and the equivariant output both move by $t$, the invariant output does not move at all.*

For signals of length $N$ the **circular shift** by $t$ positions is
$$(S_t x)[i] = x[(i - t) \bmod N],$$
so that what leaves one end comes back at the other. A plain shift instead moves the values and fills the positions left empty with zeros (black, for an image); the values pushed past the edge are lost. For an image the shift acts on both coordinates.

Lecture 4.4, slide *What convolutions preserve*, and the lecture 4 notes, §4.3 *Multi-channel 2d convolutions*, ask what a shift of the input, $x'_k = x_{k-\tau}$, does to the output of a convolution, away from the borders. The same pair of properties holds for permutations in attention: lecture 13.2, *Attention mechanisms*, shows that attention is invariant to reordering its keys and values and equivariant to reordering its queries.

A classifier should be invariant to the transformations that do not change the class: a digit moved by two pixels is the same digit. Feature maps, which say where a pattern is, are naturally asked to be equivariant. Whether a particular layer or model has either property, and for which shifts, is the subject of the warm-up, the derivation and Part 4.

## Pooling and global pooling

A **pooling** layer summarises each small window of a feature map by one number, separately for each channel. **Max pooling** takes the maximum; average pooling the mean. `nn.MaxPool2d(2)` takes the maximum over non-overlapping 2 x 2 windows (stride 2), which halves the height and the width of each map. Reducing the resolution in this way, by pooling or by a stride larger than 1, is called **down-sampling**. Lecture 4.5, *Pooling*, notes that max pooling is invariant to any permutation of the values inside a window, hence only a pseudo-invariance to small local translations.

**Global pooling** takes the window to be the whole map: **global max pooling** replaces each feature map by its largest value over all positions,
$$g_c = \max_{i, j} \; \mathrm{out}_c[i, j],$$
and global average pooling by its mean. The result is one number per channel, whatever the size of the map. In PyTorch, `nn.AdaptiveMaxPool2d(1)` computes the global maximum. Residual networks end with global average pooling and one linear layer (lecture 6.5, *Residual networks*; lecture 8.2, *Networks for image classification*); the same averaging lets a fully convolutional network accept images of any size.

**Down-sampling breaks equivariance.** A convolution with stride 1 is equivariant to every shift, but a layer that keeps one value out of every two is equivariant only to shifts by an even number of places. Take max pooling with windows of 2 (stride 2) on `[1, 1, 0, 0, 0, 0]`: the output is `[1, 0, 0]`. Shift the input one place to the right, `[0, 1, 1, 0, 0, 0]`: the output is `[1, 1, 0]`, which is not a shift of `[1, 0, 0]` at all (Exercise 8 (b) of the lecture 4 notes). Shift by two places, `[0, 0, 1, 1, 0, 0]`, and the output `[0, 1, 0]` moves by exactly one. After two such layers the maps move with the input only for shifts by a multiple of 4. The effect is called **aliasing**: sampling a signal more coarsely than its finest detail, which the sampling theorem forbids. Azulay and Weiss (2019) showed that it makes standard networks (VGG, ResNet, Inception) change their output under shifts of one pixel; Zhang (2019) reduces it by blurring before each down-sampling; Chaman and Dokmanić (2021) remove it for circular shifts by choosing which of the samples to keep from the input itself (adaptive polyphase sampling).

## Padding

A filter of width $K$ applied without padding gives an output $K - 1$ positions shorter than its input (lecture 4.4, part 2, *Padding, stride, and dilation*, where the padding is with zeros). **Padding** adds positions around the border of the input so that the output keeps the input's size (`padding=1` for a 3 x 3 filter). What goes into the added positions is a choice:

- **zero padding** fills them with zeros (`padding_mode="zeros"`, the default);
- **circular padding** fills them with the values from the opposite side of the input (`padding_mode="circular"`), as if the image were wrapped around so that its left edge touches its right edge and its top edge its bottom edge (a torus).

## Data augmentation

**Data augmentation** creates new training examples by applying transformations that should not change the label, such as small shifts, crops, rotations or changes of brightness. It teaches a property such as invariance through the data instead of building it into the architecture. Lecture 8.2, *Networks for image classification*, describes the augmentation of AlexNet (random crops, horizontal flips and colour changes, "a flipped cat is still a cat"); lecture 8.5, *DataLoader and neurosurgery*, applies such transformations on the fly, so that every epoch sees different versions of the same images. The lecture 5 notes, §6, count it among the regularisers.

## Activations with periodic structure

Module M1 asks what a network does outside the interval of its training data (**extrapolation**). Between training points, a network interpolates; outside them, the data no longer constrain what it predicts, and the inductive bias, including the choice of activation function, decides it.

- **Sine activation**: $\sigma(u) = \sin u$, as used in SIREN networks (Sitzmann et al., 2020).
- **Snake**: $\mathrm{snake}_a(u) = u + \frac{1}{a}\sin^2(a u)$, proposed for learning periodic functions (Ziyin et al., 2020). The lab's version has frequency $a = 1$: $u + \sin^2 u$.
- **Fourier analysis network (FAN)** (Dong et al., 2024): in every layer, a quarter of the outputs are $\cos(w^\top x)$, a quarter $\sin(w^\top x)$ with learned frequencies $w$, and the rest ordinary units. Implemented as `FANLayer` in `src/dllabs/models/kan.py`.

## Permutation invariance and Deep Sets

Module M2 gives a set of numbers as input. A function of a set must not depend on the order in which the elements are listed: it must be invariant to permutations. **Deep Sets** (Zaheer et al., 2017) is an architecture of the form
$$f(\{x_1, \dots, x_m\}) = \rho\Big(\sum_{i=1}^{m} \phi(x_i)\Big),$$
where $\phi$ is a small network applied to each element and $\rho$ a network applied to the sum. Attention layers are another architecture built around permutations (lecture 13 notes, §4.3 *Invariance and equivariance*): self-attention is permutation-equivariant, which is why a Transformer needs positional encodings to know where things are. The lab's version is `SumOverElements` in `src/dllabs/labs/inductive_bias/sets.py`.

## Kolmogorov-Arnold networks

The Kolmogorov-Arnold representation theorem states that every continuous function of $d$ variables on $[0, 1]^d$ can be written with sums and continuous functions of one variable:
$$f(x_1, \dots, x_d) = \sum_{q=0}^{2d} \Phi_q\Big(\sum_{p=1}^{d} \varphi_{q,p}(x_p)\Big).$$
**Kolmogorov-Arnold networks** (KAN; Liu et al., 2024) take this form as an architecture. An ordinary layer computes $\mathrm{out}_j = \sigma\big(\sum_i w_{ji} x_i + b_j\big)$, with one number per connection. A KAN layer computes
$$\mathrm{out}_j = \sum_i \varphi_{ji}(x_i),$$
where every connection carries its own learned curve $\varphi_{ji}$. The original paper builds each curve from B-splines; the lab's `KANLayer` (`src/dllabs/models/kan.py`) uses a weighted sum of 8 fixed bell-shaped bumps plus a multiple of a fixed smooth function, so that a connection costs 9 numbers instead of 1.

## MNIST-1D

**MNIST-1D** (Greydanus and Kobak, 2020) is a small synthetic data set of one-dimensional signals, 40 numbers each, in ten classes. Each signal is made from one of ten hand-drawn shapes: the shape is padded with zeros, stretched and scaled, circularly shifted, filled with smooth noise where the shape is not, tilted, and resampled to 40 numbers. It was designed so that the differences between architectures, which are hard to see on MNIST, become visible at a small computing cost. The lab's generator, `src/dllabs/data/mnist1d.py`, has an option for the largest shift.

## Names you will meet

| Name | Meaning |
|---|---|
| inductive bias | the assumptions, beyond the data, that decide which function a model learns |
| weight sharing | the same weights used at every position (convolution) or for every element (Deep Sets) |
| receptive field | the region of the input that can affect one unit |
| feature map | the output of one channel of a convolutional layer |
| down-sampling | reducing the resolution of a feature map, by pooling or by a stride above 1 |
| global max pooling | the maximum of each feature map over all positions |
| data augmentation | training on transformed copies of the examples, with the same labels |
| group-equivariant CNN | a convolutional network built to be equivariant to quarter turns and reflections as well as shifts (Cohen and Welling, 2016); later variants handle other groups |
| geometric deep learning | the study of architectures in terms of the symmetries they respect (Bronstein et al., 2021) |
| Vision Transformer (ViT) | a Transformer applied to an image cut into patches, with little built-in knowledge of images (Dosovitskiy et al., 2021); lecture 13.3 |
| ConViT | a Vision Transformer whose attention can start out local, like a convolution (d'Ascoli et al., 2021) |
| Deep Sets | $\rho(\sum_i \phi(x_i))$, a permutation-invariant network for sets (Zaheer et al., 2017) |
| KAN | a network with a learned one-variable curve on every connection (Liu et al., 2024) |
| snake | the activation $u + \frac{1}{a}\sin^2(a u)$ (Ziyin et al., 2020) |
| FAN | Fourier analysis network: layers with built-in sines and cosines of learned frequencies (Dong et al., 2024) |
| MNIST-1D | ten classes of one-dimensional signals made from shifted shapes (Greydanus and Kobak, 2020) |

## Further reading

- Goodfellow, Bengio and Courville, 2016. *Deep Learning*. MIT Press. Chapter 9 (convolutional networks; section 9.2 on sparse interactions, parameter sharing and equivariance) and section 6.4.1 (universal approximation).
- Prince, 2023. *Understanding Deep Learning*. MIT Press. Chapter 3 (shallow networks and universal approximation) and chapter 10 (convolutional networks, invariance and equivariance).
- Mitchell, 1980. "The Need for Biases in Learning Generalizations". Technical report, Rutgers University.
- Cybenko, 1989. "Approximation by Superpositions of a Sigmoidal Function". *Mathematics of Control, Signals and Systems*.
- Leshno, Lin, Pinkus and Schocken, 1993. "Multilayer Feedforward Networks with a Nonpolynomial Activation Function Can Approximate Any Function". *Neural Networks*.
- Bronstein, Bruna, Cohen and Veličković, 2021. "Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges".
- Azulay and Weiss, 2019. "Why Do Deep Convolutional Networks Generalize So Poorly to Small Image Transformations?". *JMLR* 20(184).
- Zhang, 2019. "Making Convolutional Networks Shift-Invariant Again". ICML.
- Chaman and Dokmanić, 2021. "Truly Shift-Invariant Convolutional Neural Networks". CVPR.
- Zaheer, Kottur, Ravanbakhsh, Póczos, Salakhutdinov and Smola, 2017. "Deep Sets". NeurIPS.
- Liu, Wang, Vaidya, Ruehle, Halverson, Soljačić, Hou and Tegmark, 2024. "KAN: Kolmogorov-Arnold Networks".
