# Chapter 9: Introduction to Artificial Neural Networks

- [Lab](lab.ipynb)
- [Exercise solutions](solutions.ipynb) (try the exercises first)

## Notes

### From Biological to Artificial Neurons

**ANNs (Artificial Neural Networks)** are inspired by biological neurons.

- Neurons working together can compute **propositional logic**.
- The **Transformer architecture** can process and generate all sorts of data (images, audio, ...). It is used to train very large **foundation models**.

#### Biological neuron

It consists of:

- A **cell body**, which contains most of the cell's components.
- Branching extensions called **dendrites**.
- One very long extension called the **axon**.

#### Logical computations with neurons

An artificial neuron has one or more binary inputs and one binary output. The output activates when more than a certain number of its inputs are active.

### The Perceptron

A simple ANN architecture based on the **Threshold Logic Unit (TLU)**, also called a **Linear Threshold Unit (LTU)**.

- Inputs and outputs are numbers, and each input connection has a **weight**.
- A TLU first computes a linear function of its inputs:

$$z = w_1x_1 + w_2x_2 + \dots + w_nx_n + b$$

- Then it applies a step function to the result:

$$h_{w,b}(x) = \text{step}(z) = \text{step}(w^Tx + b)$$

It is like logistic regression, but uses a **step function** instead of the logistic function.

```mermaid
flowchart LR
    x1((x1)) -- w1 --> s["Σ + b, then step"]
    x2((x2)) -- w2 --> s
    x3((x3)) -- w3 --> s
    s --> y["output"]
```

The most used step function is the **Heaviside** step function; the sign function is another option:

$$\text{heaviside}(z) = \begin{cases} 0 & \text{if } z < 0 \\ 1 & \text{if } z \ge 0 \end{cases} \qquad \text{sgn}(z) = \begin{cases} -1 & \text{if } z < 0 \\ 0 & \text{if } z = 0 \\ +1 & \text{if } z > 0 \end{cases}$$

A single TLU can be used for **simple linear binary classification**.

A perceptron is composed of one or more TLUs in a single layer, where every TLU is connected to every input. This is called a **fully connected layer** or **dense layer**. It can also be used for **multiclass classification**.

$$\hat{Y} = \phi(XW + b)$$

$\phi$ is the **activation function**. For TLUs, it is a step function.

#### How a perceptron is trained

In the biological aspect, when a neuron triggers another neuron, the connection between them grows stronger: "cells that fire together, wire together". The connection weight between two neurons tends to increase when they fire simultaneously. This is called **Hebb's rule**.

The perceptron is fed one training instance at a time. For each instance, it makes its prediction. For every output neuron that produced a wrong prediction, it reinforces the connection weights from the inputs.

$$w_{i,j}^{(\text{next step})} = w_{i,j} + \eta\,(y_j - \hat{y}_j)\,x_i$$

Because the decision boundary of each output neuron is linear, perceptrons are incapable of learning complex patterns.

#### Iris example

`load_iris(as_frame=True)`: the dataset has information on 3 types of iris flower:

1. Iris setosa
2. Iris versicolor
3. Iris virginica

- Each flower has 4 features: sepal length, sepal width, petal length, petal width.
- Each row represents one flower, and each column represents a feature.
- $X = [x_1, x_2]$, where $x_1$ is petal length and $x_2$ is petal width.
- `iris.target` has 3 types (setosa = 0, versicolor = 1, virginica = 2).
- We need to determine whether the type is setosa or not, so the target will be boolean: `True` if it's setosa, else `False`.

The perceptron is trying to learn a **decision boundary** that separates the classes. We can imagine the decision boundary as a straight line:

$$z = w_1x_1 + w_2x_2 + b$$

### Multilayer Perceptron and Backpropagation (MLP)

Example (XOR):

| Input | Network output |
|---|---|
| (0, 0) or (1, 1) | 0 |
| (0, 1) or (1, 0) | 1 |

An MLP is composed of:

- One **input layer**
- One or more layers of artificial neurons called **hidden layers**
- One **output layer**

The layers close to the input layer are usually called **lower layers**, and the ones close to the output layer are called **upper layers**.

```mermaid
flowchart LR
    x1((x1)) -- 1 --> h1["TLU (b = -3/2)"]
    x1 -- 1 --> h2["TLU (b = -1/2)"]
    x2((x2)) -- 1 --> h1
    x2 -- 1 --> h2
    h1 -- "-1" --> o["TLU (b = -1/2)"]
    h2 -- "1" --> o
    o --> y(["output"])
```

When an ANN contains a deep stack of hidden layers, it is called a **DNN (Deep Neural Network)**.

#### Training an MLP

To train an MLP, we use **gradient descent steps**.

**Backpropagation** is the main method that helps the network learn and resolve errors.

- It is the operation we use to know how each weight contributes to the error.
- It only computes the gradients. Updating the weights goes through an **optimizer**.
- We use the **chain rule** to calculate the impact of each weight on the loss.

How it works:

1. You move forward, then the algorithm measures the network's output error (loss function).
2. It computes how much each output layer parameter contributed to the error.
3. By applying the chain rule, the algorithm measures how much of these error contributions came from the connections in these layers, until it reaches the input layer.

```mermaid
flowchart LR
    a["Forward propagation<br>input → hidden layer → output"] --> b["Predicted output vs. actual<br>loss calculation"] --> c["Backward propagation<br>output → hidden layer → input"]
```

#### Activation functions

We replace the step function with the **logistic function**, because the step function contains flat segments, so there is no gradient to work with.

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

**Hyperbolic tangent function**

$$\tanh(z) = 2\sigma(2z) - 1$$

- S-shaped, continuous and differentiable.
- Its output ranges from -1 to 1, which helps speed up convergence.

**Rectified linear unit function (ReLU)**

$$\text{ReLU}(z) = \max(0, z)$$

- Not differentiable at $z = 0$.
- Its derivative is 0 when $z < 0$.

### Building and Training MLPs with Scikit-Learn

- 

### Regression MLPs

- 

### Classification MLPs

- 

## Key takeaways

- 

## Questions to revisit

- 

## My exercise answers

- 
