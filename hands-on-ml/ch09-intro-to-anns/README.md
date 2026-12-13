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
