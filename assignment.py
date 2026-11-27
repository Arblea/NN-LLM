import time
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader


# ------------------------------------------------------------
# Part 3.1: Generate the dataset
# ------------------------------------------------------------
torch.manual_seed(42)

X = torch.randn(1000, 2)
y = (X[:, 0] * X[:, 1] > 0).float().reshape(-1, 1)

X_train = X[:800]
y_train = y[:800]
X_test = X[800:]
y_test = y[800:]

dataset = TensorDataset(X_train, y_train)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

plt.figure()
plt.scatter(X[:, 0], X[:, 1], c=y.squeeze(), cmap="coolwarm")
plt.xlabel("x1")
plt.ylabel("x2")
plt.title("Binary Classification Dataset")
plt.colorbar()
plt.savefig("dataset.png", dpi=150, bbox_inches="tight")
plt.show()


# ------------------------------------------------------------
# Part 3.2: Implement the required neural network
# ------------------------------------------------------------
class NeuralNetwork(nn.Module):
    def __init__(self, hidden_size=16):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)


model = NeuralNetwork()
print(model)

total = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)
print("Total parameters:", total)


# ------------------------------------------------------------
# Part 3.3: Train the neural network
# ------------------------------------------------------------
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

loss_history = []
epochs = 100

for epoch in range(epochs):
    model.train()
    total_loss = 0.0

    for batch_X, batch_y in dataloader:
        predictions = model(batch_X)
        error = criterion(predictions, batch_y)

        optimizer.zero_grad()
        error.backward()
        optimizer.step()

        total_loss += error.item()

    average_loss = total_loss / len(dataloader)
    loss_history.append(average_loss)

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch + 1}, Loss: {average_loss:.4f}")

plt.figure()
plt.plot(range(1, epochs + 1), loss_history)
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("Neural Network Training")
plt.grid()
plt.savefig("training_loss.png", dpi=150, bbox_inches="tight")
plt.show()


# ------------------------------------------------------------
# Part 3.4: Evaluate the neural network
# ------------------------------------------------------------
model.eval()
with torch.no_grad():
    probabilities = model(X_test)
    predictions = (probabilities >= 0.5).float()
    accuracy = (predictions == y_test).float().mean().item()

print(f"Testing accuracy: {accuracy:.4f}")

samples = torch.tensor([
    [2.0, 3.0],
    [-2.0, 3.0],
    [2.0, -3.0],
    [-2.0, -3.0]
])

with torch.no_grad():
    sample_probabilities = model(samples)
    sample_classes = (sample_probabilities >= 0.5).float()

print("\\nSample predictions:")
for sample, probability, predicted_class in zip(
    samples, sample_probabilities, sample_classes
):
    expected_class = float((sample[0] * sample[1] > 0).item())
    print(
        f"Input: {sample.tolist()}, "
        f"Probability: {probability.item():.4f}, "
        f"Predicted class: {int(predicted_class.item())}, "
        f"Expected class: {int(expected_class)}"
    )


# ------------------------------------------------------------
# Part 3.5: Compare four neural network architectures
# ------------------------------------------------------------
class FlexibleNeuralNetwork(nn.Module):
    def __init__(self, hidden_sizes):
        super().__init__()
        layers = []
        input_size = 2

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(input_size, hidden_size))
            layers.append(nn.ReLU())
            input_size = hidden_size

        layers.append(nn.Linear(input_size, 1))
        layers.append(nn.Sigmoid())
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


architectures = {
    "Model A": [4],
    "Model B": [16],
    "Model C": [16, 16],
    "Model D": [32, 32, 32]
}


def train_model(hidden_sizes):
    torch.manual_seed(42)
    model = FlexibleNeuralNetwork(hidden_sizes)

    model_dataloader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=32,
        shuffle=True,
        generator=torch.Generator().manual_seed(42)
    )

    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    history = []
    start = time.perf_counter()

    for epoch in range(100):
        model.train()
        total_loss = 0.0

        for batch_X, batch_y in model_dataloader:
            predictions = model(batch_X)
            error = criterion(predictions, batch_y)

            optimizer.zero_grad()
            error.backward()
            optimizer.step()

            total_loss += error.item()

        history.append(total_loss / len(model_dataloader))

    training_time = time.perf_counter() - start

    model.eval()
    with torch.no_grad():
        probabilities = model(X_test)
        predictions = (probabilities >= 0.5).float()
        accuracy = (predictions == y_test).float().mean().item()

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return {
        "model": model,
        "parameters": parameters,
        "loss": history[-1],
        "accuracy": accuracy,
        "time": training_time,
        "history": history
    }


results = {}

for name, architecture in architectures.items():
    result = train_model(architecture)
    results[name] = result

    print(name)
    print("Parameters:", result["parameters"])
    print("Final Loss:", f'{result["loss"]:.6f}')
    print("Accuracy:", f'{result["accuracy"]:.4f}')
    print("Training Time:", f'{result["time"]:.4f}', "seconds")
    print("-" * 40)


# Plot the loss curves for all four architectures.
plt.figure()
for name, result in results.items():
    plt.plot(result["history"], label=name)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Comparison of Neural Networks")
plt.legend()
plt.grid()
plt.savefig("architecture_loss_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
