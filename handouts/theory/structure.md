# Structure beyond grids: theory

## In the lectures

- No lecture of the course is about graphs, graph neural networks or message passing (they are not in the syllabus). Every graph section of this note is self-contained.
- Lecture 3.6, *Back-propagation*: the chain rule as a product of Jacobians, the reason a gradient through many layers can vanish.
- Lecture 4.1, *DAG networks*, with Lecture 4 notes §1.7 *Weight sharing and Siamese networks*: weight sharing; a message-passing layer uses the same weights at every node.
- Lecture 4.4, *Convolutions*: a convolution is equivariant to translations; message passing does for the nodes of a graph what a convolution does for the positions of an image.
- Lecture 5.5, *Parameter initialization* (its slides *Weight initialization*), with Lecture 5 notes §5.1 *The gradient can vanish or explode*: the gradient can vanish or explode, and the scale of the initial weights decides which.
- Lecture 6.1, *Benefits of depth* (its slide *The price of depth: the gradient*): the gradient must not vanish.
- Lecture 6.4, *Batch normalization*: normalisation layers, which the plain layers of this lab do not have.
- Lecture 6.5, *Residual networks*: the residual block; the box on why the gradient flows through residual blocks, in Lecture 6 notes §5.5 *Performance*, shows why its Jacobian $I + J$ keeps the gradient from vanishing.
- Lecture 8.2, *Networks for image classification*, slide *Data augmentation in AlexNet*, with Lecture 8 notes §2 *Networks for image classification*: label-preserving transformations of the training images (crops, flips, colour changes), and predictions averaged over crops and their reflections at test time.
- Lecture 12.1, *Recurrent neural networks*: a network for inputs that come in an order, a sequence; the nodes of a graph have none.
- Lecture 13.2, *Attention mechanisms*, slides *Self attention and cross attention* and *Permutation invariance and equivariance*, with Lecture 13 notes §4.3 *Invariance and equivariance*: the two properties defined [below](#invariance-and-equivariance), proved for attention with permutations of the rows of its inputs. Module M3 reads attention next to the graph layer.

What this lab adds: graphs, message passing, homophily, oversmoothing and the Weisfeiler-Lehman limit are new. Part 2 asks why a deep message-passing network fails, with two controls the lectures do not run: averaging without learned layers, and learned layers without averaging. Part 4 builds a symmetry into a model by averaging, and compares it with data augmentation (Lecture 8.2), for rotations rather than the translations, crops and flips of the lectures.

| In the lectures | In this lab |
|---|---|
| layer $l$: $x^{(l)} = \sigma(w^{(l)} x^{(l-1)} + b^{(l)})$, $l = 1, \dots, L$ (lectures 3 and 6) | $\mathbf{h}^{(\ell+1)} = \sigma(W^{(\ell)} \mathbf{h}^{(\ell)} + \mathbf{b}^{(\ell)})$: $\mathbf{h}$ for the node embeddings, the index shifted by one |
| residual block $y = \sigma(x + f(x))$, activation after the addition (lecture 6.5) | $\mathbf{h} + \mathrm{ReLU}(W \mathbf{h} + \mathbf{b})$: identity plus one layer (with the averaging inside $W$'s input). Like the "pre-activation" block the lecture 6 notes mention, it has nothing after the addition; unlike it, it has no normalisation and the ReLU sits at the end of the branch |
| "invariance in translation" as the property of a convolution (title of a lecture 4.4 slide) | equivariance; invariance means that the output does not change at all |
| global **average** pooling (lecture 6.5) | the classifiers of Part 4 use global **max** pooling (`conv-global-pool`) |
| a permutation $\sigma$ of the rows, $\sigma(X) = PX$ with $P$ a permutation matrix; $Q$ the queries (lecture 13.2 and its notes) | $Q$ a permutation matrix; $P = \tilde{D}^{-1}\tilde{A}$ the averaging matrix |

## Graphs

A *graph* $G = (V, E)$ is a set of $n$ *nodes* (vertices) $V$ and a set of *edges* $E$, each joining two nodes. The handout's graphs are *undirected*: an edge $\{u, v\}$ joins $u$ to $v$ and $v$ to $u$. The *neighbours* of a node $v$, written $\mathcal{N}(v)$, are the nodes joined to it by an edge. A *path* is a sequence of nodes in which consecutive ones are neighbours, the *distance* between two nodes is the number of edges on the shortest path between them, and a graph is *connected* if every pair of nodes is joined by some path. A *cycle* (ring) of $k$ nodes is $k$ nodes joined in a loop; a triangle is a cycle of three.

Molecules (atoms and bonds), road networks (junctions and roads), social networks (people and friendships), citation networks and the triangle meshes of computer graphics are graphs. An image is a graph too, a grid in which each pixel is joined to its neighbours, and a sentence is a chain. What sets general graphs apart is that the nodes have no natural order and no fixed number of neighbours, so the layers of the earlier lectures do not apply directly: a convolution needs a grid, a recurrent network (Lecture 12.1) needs an order.

## Adjacency and degree

Number the nodes $1, \ldots, n$. The *adjacency matrix* $A \in \{0, 1\}^{n \times n}$ has $A_{uv} = 1$ if $u$ and $v$ are joined by an edge and 0 otherwise; for an undirected graph it is symmetric. The *degree* of node $v$ is its number of neighbours, $d_v = \sum_u A_{vu}$, and the *degree matrix* $D$ is the diagonal matrix with $D_{vv} = d_v$.

Message passing usually lets a node keep part of its own vector, which amounts to adding a *self-loop* to every node: $\tilde{A} = A + I$, with degrees $\tilde{d}_v = d_v + 1$ and degree matrix $\tilde{D}$. The matrix

$$P = \tilde{D}^{-1} \tilde{A}, \qquad P_{vu} = \frac{\tilde{A}_{vu}}{\tilde{d}_v},$$

has rows that sum to 1, and $(PH)_v$ is the average of the rows of $H$ over $v$ and its neighbours. This is `normalised` in `dllabs/graphs/message_passing.py`. For example, for a triangle 1 - 2 - 3 with a fourth node joined to node 3,

$$\tilde{A} = \begin{pmatrix} 1 & 1 & 1 & 0 \\ 1 & 1 & 1 & 0 \\ 1 & 1 & 1 & 1 \\ 0 & 0 & 1 & 1 \end{pmatrix}, \qquad P = \begin{pmatrix} 1/3 & 1/3 & 1/3 & 0 \\ 1/3 & 1/3 & 1/3 & 0 \\ 1/4 & 1/4 & 1/4 & 1/4 \\ 0 & 0 & 1/2 & 1/2 \end{pmatrix}.$$

## Node features and embeddings

The input of a graph network is a matrix $X \in \mathbb{R}^{n \times d}$ whose row $\mathbf{x}_v$ holds the *node features* of node $v$: the numbers known about it before any computation (in Part 1, two noisy numbers per node; in Part 3, a constant). After layer $\ell$ of the network, node $v$ has a vector $\mathbf{h}_v^{(\ell)}$, its *node embedding* (also called its hidden state or representation), with $\mathbf{h}_v^{(0)} = \mathbf{x}_v$. Stacked as rows they form $H^{(\ell)} \in \mathbb{R}^{n \times d_\ell}$.

Three kinds of task are common:

- *node classification*: one prediction per node, read from its final embedding. In Part 1 only a few nodes have labels during training and the others are to be predicted, which is called *semi-supervised* node classification;
- *graph classification*: one prediction for the whole graph, read from a *readout* that combines all node embeddings, for example their sum $\sum_v \mathbf{h}_v^{(L)}$ (`GraphNetwork.whole_graph`);
- *edge* (link) prediction: whether two nodes should be joined.

## Message passing

A *message-passing layer* updates every node from its own embedding and those of its neighbours, with the same weights for every node. The general form (Gilmer et al., 2017) is

$$\mathbf{h}_v^{(\ell+1)} = \phi\Big(\mathbf{h}_v^{(\ell)},\ \bigoplus_{u \in \mathcal{N}(v)} \psi\big(\mathbf{h}_v^{(\ell)}, \mathbf{h}_u^{(\ell)}\big)\Big),$$

where $\psi$ computes a *message* from each neighbour, $\bigoplus$ is an *aggregation* that combines any number of messages into one vector (sum, mean or maximum), and $\phi$ is the *update*. A *graph neural network* (GNN) stacks $L$ such layers. The set of nodes that can influence a node's final embedding is its *receptive field*, as in a convolutional network; it grows with every layer.

![A small graph with one node v, its three neighbours sending messages to it, and the steps of one layer: messages, aggregation by sum, mean or max, and update to the new embedding of v.](figures/structure-message-passing.svg)

*Only the neighbours of $v$ send messages to it in one layer; the same functions are used at every node.*

The layer of this lab, `GraphLayer` followed by the activation in `GraphNetwork`, is the simplest case: average over the node and its neighbours, then a linear map and a ReLU,

$$H^{(\ell+1)} = \operatorname{ReLU}\big(P\, H^{(\ell)} W^{(\ell)} + \mathbf{1}\mathbf{b}^{(\ell)\top}\big),$$

with a weight matrix $W^{(\ell)}$ and a bias $\mathbf{b}^{(\ell)}$ shared by all nodes. The *graph convolutional network* (GCN) of Kipf and Welling (2017) is the same layer with the symmetric normalisation $\tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2}$ in place of $P$. With `aggregate="sum"` (Part 3) the layer uses $(I + A)\, H^{(\ell)}$ instead: the node's own vector plus the sum over its neighbours.

The operation is called a graph convolution because it generalises a convolution: on a grid, a $3 \times 3$ convolution also combines each pixel with its neighbours using shared weights. The difference is that a pixel's neighbours have fixed positions (up, left, ...) with a weight for each, while a node's neighbours are an unordered set, so they all share one weight.

The number of layers is the `--rounds` option of `communities`, `rings` and `tree`: one round of message passing is one layer.

## Homophily

A graph is *homophilous* when edges mostly join nodes of the same class: friends tend to share interests, papers tend to cite papers on the same topic. One measure is the *edge homophily ratio*, the fraction of edges whose two ends have the same label,

$$h = \frac{\big|\{\{u, v\} \in E : y_u = y_v\}\big|}{|E|}.$$

The opposite, edges that mostly join nodes of different classes (buyers and sellers, a protein and the molecules it binds), is *heterophily*. Averaging over neighbours mixes a node's embedding with those of the nodes it is joined to, so whether that helps a classifier depends on which nodes are joined. The *stochastic block model* used to generate Part 1's graph (`two_communities`) joins two nodes with a probability that depends only on their groups: 0.08 inside a group and 0.01 between groups.

## Aggregation and expressivity

An aggregation receives the neighbours' vectors as a *multiset*: a set in which the same element may occur several times, with no order. Sum, mean and maximum all ignore the order, but they keep different information about the multiset:

- the **mean** keeps the proportions of the elements, not their number: $\{a, b\}$ and $\{a, a, b, b\}$ have the same mean;
- the **maximum** keeps which elements are present, not how often: $\{a, b\}$ and $\{a, a, b\}$ have the same maximum;
- the **sum** keeps both. With suitable per-element transformations before it, a sum can map different multisets to different vectors.

The *expressivity* (expressive power) of a GNN is its ability to map different graphs, or different neighbourhoods, to different outputs. Xu, Hu, Leskovec and Jegelka (2019) showed that the sum is the most expressive of the three: every pair of neighbourhoods that the mean or the maximum tells apart, the sum can tell apart too, and their Graph Isomorphism Network (GIN) uses it for that reason. Mean and maximum have other merits, such as robustness to degree.

## The Weisfeiler-Lehman test
<!-- after: rings -->

Two graphs are *isomorphic* if one becomes the other by renumbering its nodes. No polynomial-time algorithm is known that decides, for any two graphs, whether they are isomorphic. The *Weisfeiler-Lehman (WL) test*, also called colour refinement, is a fast heuristic for it. Every node starts with the same colour (or a colour given by its features). In each iteration, every node receives a new colour determined by its own colour and the multiset of its neighbours' colours:

$$c^{(\ell+1)}(v) = \operatorname{hash}\Big(c^{(\ell)}(v),\ \{\!\{ c^{(\ell)}(u) : u \in \mathcal{N}(v) \}\!\}\Big),$$

where $\{\!\{ \cdot \}\!\}$ denotes a multiset and the hash gives different colours to different inputs. The iterations stop when the partition of the nodes into colours no longer changes. If at some iteration the two graphs have different *histograms* of colours (how many nodes have each colour), they are certainly not isomorphic. If the histograms stay the same, the test is inconclusive.

This section states in general the limit that Part 3 meets. A message-passing layer has the form of one WL iteration, with a learned function in place of the hash. Xu et al. (2019) and Morris et al. (2019) proved that a message-passing GNN can distinguish two graphs only if the WL test distinguishes them, and that a GNN with sum aggregation and injective updates (GIN) reaches that bound. Graph networks that go beyond it add information that plain message passing cannot compute, such as counts of small substructures, or pass messages between groups of nodes (higher-order networks).

## Oversmoothing

Applying the averaging matrix $P$ again and again, with no learned weights in between, replaces every node's vector by an average over a growing neighbourhood. The differences between nodes shrink with every application. *Oversmoothing* is the name for node embeddings becoming increasingly similar as message-passing layers are stacked, until nodes can no longer be told apart (Li, Han and Wu, 2018). How fast it happens depends on the graph, and learned weights and nonlinearities between the averaging steps can slow it or counteract it.

## Depth and residual connections

A reminder from lectures 6.1, *Benefits of depth*, and 6.5, *Residual networks*. In a plain stack of layers $\mathbf{h}^{(\ell+1)} = \sigma(W^{(\ell)} \mathbf{h}^{(\ell)} + \mathbf{b}^{(\ell)})$, each layer multiplies the variations of its input by a factor that depends on the weights and on the activation. If that factor is below 1 on average, the part of the output that depends on the input shrinks geometrically with depth (a *vanishing signal*), and by the chain rule so do the gradients that reach the first layers (*vanishing gradients*); above 1, both grow (*exploding*). Initialisation schemes such as He initialisation (Lecture 5.5) choose the scale of the weights to keep the factor near 1, and normalisation layers (Lecture 6.4) rescale the activations at every layer.

A *residual connection* (skip connection; He et al., 2016) adds a layer's input to its output,

$$\mathbf{h}^{(\ell+1)} = \mathbf{h}^{(\ell)} + F^{(\ell)}\big(\mathbf{h}^{(\ell)}\big),$$

so the Jacobian of the layer is $I + \partial F^{(\ell)} / \partial \mathbf{h}^{(\ell)}$, and the identity gives the signal and the gradient a path through the network that no layer can shrink. In `GraphNetwork`, `skip=True` adds each layer's output to its input from the second layer on (the first layer changes the size of the vectors, so it cannot be added).

## Invariance and equivariance

Lecture 4.4 met equivariance for translations, and Lecture 13.2 proves both properties for attention, with permutations; here they are in the general form. A *symmetry* of a task is a transformation of the input that should not change the answer, or should change it in a predictable way. The transformations of interest form a *group* $G$: they can be composed, each has an inverse, and doing nothing is one of them. Write $g \cdot x$ for the input transformed by $g \in G$. A function $f$ is

- **invariant** to $G$ if $f(g \cdot x) = f(x)$ for every $g \in G$ and every $x$: the output does not change;
- **equivariant** to $G$ if $f(g \cdot x) = g \cdot f(x)$ for every $g$ and $x$: transforming the input transforms the output in the corresponding way (the action of $g$ on outputs can differ from that on inputs).

**Permutations.** Renumbering the nodes of a graph is a permutation, represented by a permutation matrix $Q$ (one 1 in every row and every column). It changes the features to $QX$ and the adjacency to $Q A Q^\top$, but the graph is the same graph. A node-level GNN must be *permutation-equivariant*, $F(QX, QAQ^\top) = Q\,F(X, A)$: renumbering the nodes renumbers the outputs in the same way. A graph-level GNN must be *permutation-invariant*, $F(QX, QAQ^\top) = F(X, A)$. A layer that is not, for example a dense layer applied to the flattened matrix $X$, gives different answers for different numberings of the same graph. The lecture 13 notes write the same renumbering as $\sigma(X) = PX$ (§4.3), with $P$ the permutation matrix; this note keeps $P$ for the averaging matrix.

![The same four-node graph with two numberings; each node keeps its own coloured output, the rows of the node-level output are reordered with the numbering, and the graph-level readout is the same number.](figures/structure-permutation.svg)

*Follow one colour: the node keeps its output when renumbered, only its row changes; the readout does not change at all.*

**Rotations.** Let $R$ rotate an image by 90 degrees (`torch.rot90`). The rotations by multiples of 90 degrees, $\{I, R, R^2, R^3\}$ with $R^4 = I$, form the *cyclic group* $C_4$. A digit classifier invariant to $C_4$ gives the same output for an image and for its three rotations by quarter turns. The group of all rotations of the plane, by any angle, is $SO(2)$; $C_4$ is a subgroup of it.

A convolutional layer is equivariant to translations (lecture 4.4, *Convolutions*), not to rotations.

## Data augmentation

*Data augmentation* trains on transformed copies of the training examples, here digits rotated by random quarter turns (`--augment quarter-turns`) or by random angles (`--augment any-angle`), with the label unchanged. It teaches a symmetry from examples. AlexNet was trained with random crops, horizontal flips and colour changes (Lecture 8.2, slide *Data augmentation in AlexNet*). It works with any architecture and any transformation you can apply to the data, including ones that are not a group or only approximately symmetric (crops, colour changes). It gives no guarantee: the trained model is only approximately invariant, and only on inputs like those it was trained on.

## Group averaging and test-time augmentation

A symmetry can instead be built into the model. The simplest construction for a finite group $G$ is *group averaging* (also called symmetrisation): run any network $g_\theta$ on every transformed copy of the input and average the outputs,

$$f(x) = \frac{1}{|G|} \sum_{h \in G} g_\theta(h \cdot x).$$

For $C_4$ this is $f(x) = \big(g(x) + g(Rx) + g(R^2x) + g(R^3x)\big)/4$, the construction of `QuarterTurnInvariant` in `dllabs/models/classifiers.py`. The derivation at the end of the handout asks you to prove that $f$ is invariant, and to find what the proof needs. An equivariant version averages $h^{-1} \cdot g_\theta(h \cdot x)$ instead.

*Test-time augmentation* (TTA) applies the same idea only when the model is used: the model is trained in the usual way, and at test time its predictions on several transformed copies of the input are averaged. In this lab the copies are the four quarter turns (`--average-at-test`). AlexNet did the same with five crops of the image and their horizontal reflections (Lecture 8.2).

## Deep Sets

A set has no order, so a function of a set must be permutation-invariant. *Deep Sets* (Zaheer et al., 2017) builds such a function by applying one network $\varphi$ to every element, summing, and applying a second network $\rho$:

$$f(\{x_1, \ldots, x_m\}) = \rho\Big(\sum_{i=1}^{m} \varphi(x_i)\Big).$$

The sum makes $f$ invariant to the order of the elements by construction, and it works for sets of any size. Zaheer et al. showed that, under mild conditions, every permutation-invariant function of a set can be written in this form. `SumOverElements` in `dllabs/labs/inductive_bias/sets.py` is this model, with $\rho$ a single linear layer.

## Equivariant networks

Group averaging enforces a symmetry only at the output. *Equivariant networks* make every layer equivariant, so that the intermediate features transform predictably as well.

- *Group-equivariant convolutional networks* (G-CNNs; Cohen and Welling, 2016) extend convolution from translations to a group that also contains rotations and reflections: each feature map gets one channel per rotation, and rotating the input rotates the maps and shifts these channels.
- *Steerable* networks (Cohen and Welling, 2017) obtain the same property for continuous groups with filters built from fixed basis functions.
- *E(n)-equivariant graph networks* (Satorras, Hoogeboom and Welling, 2021) pass messages between points in space, such as atoms, using only quantities that do not change under rotations and translations (distances), and update the positions in a way that rotates with the input.

## Names you will meet

| Name | In one clause |
|---|---|
| Graph convolutional network, GCN (Kipf and Welling, 2017) | The averaging layer of this lab with the symmetric normalisation $\tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2}$ |
| Graph Isomorphism Network, GIN (Xu et al., 2019) | A GNN with sum aggregation followed by an MLP; its expressive power is discussed in the Weisfeiler-Lehman section |
| Graph attention network, GAT (Veličković et al., 2018) | Each node weighs its neighbours with learned attention weights instead of averaging them |
| Message-passing neural network (Gilmer et al., 2017) | The general framework of messages, aggregation and update, introduced for molecules |
| Heterophily | Edges that mostly join nodes of different classes |
| Over-squashing | Information from many distant nodes having to pass through few edges and fixed-size vectors |
| G-CNN (Cohen and Welling, 2016) | A convolutional network whose layers are equivariant to rotations and reflections |
| Deep Sets (Zaheer et al., 2017) | Sum of per-element features followed by a network: a model of functions of sets |
| GraphCast (Lam et al., 2023) | A graph network for medium-range weather forecasting on a mesh covering the globe |
| Learned particle simulators (Sanchez-Gonzalez et al., 2020) | Graph networks in which particles are nodes and one pass is one time step of a fluid or granular simulation |

## Further reading

- Sanchez-Lengeling, Reif, Pearce and Wiltschko (2021). *A gentle introduction to graph neural networks.* Distill.
- Hamilton (2020). *Graph Representation Learning.* Morgan and Claypool (Synthesis Lectures on Artificial Intelligence and Machine Learning).
- Kipf and Welling (2017). *Semi-supervised classification with graph convolutional networks.* ICLR.
- Xu, Hu, Leskovec and Jegelka (2019). *How powerful are graph neural networks?* ICLR.
- Bronstein, Bruna, Cohen and Veličković (2021). *Geometric deep learning: Grids, groups, graphs, geodesics, and gauges.* arXiv.
- Zaheer, Kottur, Ravanbakhsh, Póczos, Salakhutdinov and Smola (2017). *Deep sets.* NeurIPS.
- Cohen and Welling (2016). *Group equivariant convolutional networks.* ICML.
