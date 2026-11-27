# Neural Network Training and GPU Performance — Written Answers

## Part 1: Neural Network Architecture and Forward Propagation

### Task 1.1: Network architecture

The network has 2 input neurons, 3 hidden neurons using ReLU, and 1 output neuron using sigmoid.

- Hidden-layer weights: 2 inputs × 3 hidden neurons = **6**
- Output-layer weights: 3 hidden neurons × 1 output neuron = **3**
- Biases: 3 hidden biases + 1 output bias = **4**
- Total trainable parameters: 6 + 3 + 4 = **13**

### Task 1.2: Forward propagation

Inputs: x1 = 2.0 and x2 = 3.0.

Hidden neuron H1:

z1 = (2.0 × 0.5) + (3.0 × 0.2) − 0.3 = 1.3

ReLU(1.3) = **1.3**

Hidden neuron H2:

z2 = (2.0 × −0.4) + (3.0 × 0.6) + 0.1 = 1.1

ReLU(1.1) = **1.1**

Hidden neuron H3:

z3 = (2.0 × 0.3) + (3.0 × −0.5) + 0.2 = −0.7

ReLU(−0.7) = **0**

Output neuron weighted sum:

z_out = (1.3 × 0.4) + (1.1 × −0.2) + (0 × 0.5) + 0.1

z_out = 0.52 − 0.22 + 0 + 0.1 = **0.4**

Sigmoid output:

p = 1 / (1 + e^(−0.4)) = **0.5987** (approximately)

Since 0.5987 is greater than 0.5, the predicted class is **1**.

### Task 1.3: Loss calculation

The target is 1 and the predicted probability is approximately 0.5986877.

Squared error:

(1 − 0.5986877)^2 = **0.1611** (approximately)

Binary cross-entropy:

−[1 × ln(0.5986877) + (1 − 1) × ln(1 − 0.5986877)]

= −ln(0.5986877) = **0.5130** (approximately)

Binary cross-entropy is commonly used for binary classification because it measures the difference between the true binary label and the predicted probability. It penalizes confident incorrect predictions and works naturally with a sigmoid output.

## Part 2: Backpropagation and Gradient Descent

### Task 2.1: Forward pass

Given x1 = 2, x2 = 1, w1 = 0.4, w2 = 0.2, and b = 0.1:

z = (2 × 0.4) + (1 × 0.2) + 0.1 = **1.1**

The ReLU output is y = max(0, 1.1) = **1.1**.

Target = 2.0.

L = (1.1 − 2.0)^2 = (−0.9)^2 = **0.81**.

### Task 2.2: Backpropagation

Because z = 1.1 is positive, the derivative of ReLU is 1.

The chain rule gives:

∂L/∂y = 2(y − target) = 2(1.1 − 2.0) = −1.8

∂y/∂z = 1

∂z/∂w1 = x1 = 2

∂z/∂w2 = x2 = 1

∂z/∂b = 1

Therefore:

∂L/∂w1 = (−1.8)(1)(2) = **−3.6**

∂L/∂w2 = (−1.8)(1)(1) = **−1.8**

∂L/∂b = (−1.8)(1)(1) = **−1.8**

### Task 2.3: Parameter update

Learning rate = 0.05.

w1_new = 0.4 − 0.05(−3.6) = **0.58**

w2_new = 0.2 − 0.05(−1.8) = **0.29**

b_new = 0.1 − 0.05(−1.8) = **0.19**

### Task 2.4: Second forward pass

Using the updated parameters:

z_new = (2 × 0.58) + (1 × 0.29) + 0.19 = **1.64**

The ReLU output is **1.64**.

New loss = (1.64 − 2.0)^2 = (−0.36)^2 = **0.1296**.

The loss decreased from 0.81 to 0.1296. The gradient descent step improved the prediction because the new output, 1.64, is closer to the target of 2.0.

## Part 3: PyTorch Implementation

Run `assignment.py` or the notebook to generate the dataset plot, train the networks, print the test accuracy and sample predictions, compare architectures, and save the loss plots.

### Task 3.1: Dataset

1. Training samples: **800**. Testing samples: **200**.
2. Each sample contains **2 features**.
3. `X_train` has shape **(800, 2)** and `y_train` has shape **(800, 1)**.
4. A sample is class 1 when `X[:, 0] * X[:, 1] > 0`; otherwise it is class 0.
5. `shuffle=True` randomizes the order of training samples each epoch so the model does not always see them in the same order.

### Task 3.2: Network and parameter count

The network is Linear(2, 16) → ReLU → Linear(16, 16) → ReLU → Linear(16, 1) → Sigmoid.

- First linear layer: (2 × 16) + 16 = 48 parameters.
- Second linear layer: (16 × 16) + 16 = 272 parameters.
- Output layer: (16 × 1) + 1 = 17 parameters.
- Total: **337 trainable parameters**.

### Task 3.3: Training loop explanations

- `model.train()` puts the model in training mode.
- `optimizer.zero_grad()` clears gradients from the previous batch.
- `error.backward()` calculates gradients using backpropagation.
- `optimizer.step()` updates the model parameters using those gradients.

### Task 3.4: Evaluation explanations

`model.eval()` puts the model in evaluation mode. This changes the behavior of layers such as dropout and batch normalization, if present. `torch.no_grad()` disables gradient tracking during evaluation, reducing memory use and computation.

The program converts probabilities into classes using a 0.5 threshold. It then compares predictions with `y_test` to calculate testing accuracy. The four sample probabilities and classes are printed when the script runs.

### Task 3.5: Architecture comparison

The program trains Models A–D separately using the same dataset, Adam optimizer, learning rate, batch size, and epoch count. It prints each model's parameter count, final training loss, testing accuracy, and training time, and plots their loss curves.

The results are experimental and may vary with hardware and runtime conditions. Use the values printed by your own run to complete the assignment's comparison table. Do not treat timing values from another computer as your own.

The expected parameter counts are:

- Model A [4]: **17**
- Model B [16]: **65**
- Model C [16, 16]: **337**
- Model D [32, 32, 32]: **2,241**

For the discussion questions, use the experimental results from your run:
1. The highest-accuracy model is the one with the largest testing accuracy in your results.
2. The model that took the most time is the one with the largest measured training time.
3. Increasing the number of hidden layers does **not** always improve testing accuracy; compare the measured accuracies.
4. The best balance is the model that achieves strong accuracy without unnecessary training time or model size.
