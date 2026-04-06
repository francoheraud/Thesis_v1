import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt  

# Neural Network Basics Tutorial
# ==============================

# What is a Neural Network?
# A neural network is a computational model inspired by the human brain.
# It consists of layers of interconnected nodes (neurons) that process information.
# Each connection has a weight, and neurons have biases.

# Basic Components:
# - Input Layer: Receives the input data
# - Hidden Layers: Process the data through weighted connections and activation functions
# - Output Layer: Produces the final prediction
# - Activation Functions: Introduce non-linearity (e.g., ReLU, sigmoid, tanh)
# - Loss Function: Measures how well the network predicts (e.g., MSE for regression)
# - Optimizer: Updates weights to minimize loss (e.g., Adam, SGD)

# Simple Example: Linear Regression with Neural Network
# ======================================================

# Generate synthetic data: y = 2*x + 1 + noise
np.random.seed(42)
x = np.linspace(0, 10, 100)
y = 2 * x + 1 + np.random.normal(0, 1, 100)

# Convert to PyTorch tensors
X = torch.tensor(x, dtype=torch.float32).view(-1, 1)  # Shape: (100, 1)
Y = torch.tensor(y, dtype=torch.float32).view(-1, 1)  # Shape: (100, 1)

# Define a simple neural network with one hidden layer
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.layer1 = nn.Linear(1, 10)  # Input: 1, Hidden: 10
        self.layer2 = nn.Linear(10, 1)  # Hidden: 10, Output: 1

    def forward(self, x):
        x = torch.relu(self.layer1(x))  # Activation function
        x = self.layer2(x)
        return x

# Create the model
model = SimpleNN()

# Define loss function and optimizer
criterion = nn.MSELoss()  # Mean Squared Error
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Training loop
num_epochs = 10  # Reduced for testing
for epoch in range(num_epochs):
    # Forward pass
    outputs = model(X)
    loss = criterion(outputs, Y)

    # Backward pass and optimization
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')  # Print every epoch

# Test the model
with torch.no_grad():
    predicted = model(X).numpy()

# Plot results
plt.figure(figsize=(10, 6))
plt.scatter(x, y, label='True data')
plt.plot(x, predicted, 'r-', label='NN prediction')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Neural Network Linear Regression')
plt.legend()
plt.grid(True)
plt.savefig('nn_linear_regression.png')
plt.close()

print("Learned parameters:")
print("Layer 1 weights:", model.layer1.weight.data)
print("Layer 1 bias:", model.layer1.bias.data)
print("Layer 2 weights:", model.layer2.weight.data)
print("Layer 2 bias:", model.layer2.bias.data)

# The network learned to approximate y = 2x + 1
# In a single neuron, it would be weight* x + bias ≈ 2x + 1

# Applying to RC Thermal Model Parameter Estimation
# ==================================================

# For RC thermal models, we want to estimate parameters like resistances (R) and capacitances (C)
# from input-output data (temperatures, heat inputs, etc.).

# One approach: Use NN to learn the system dynamics
# Generate training data from the known model, then train NN to predict next temperature

# Let's create synthetic data from the thermal model
# (Simplified version for demonstration)

# Simple RC model: dT/dt = (T_ext - T)/tau + Q/C, where tau = R*C
def simple_rc_model(T, T_ext, Q, R, C, dt):
    tau = R * C
    dT = (T_ext - T) / tau + Q / C
    return T + dT * dt

# True parameters
R_true = 1.0
C_true = 1.0

# Generate data
np.random.seed(42)
time_steps = 1000
dt = 0.1
T = [20.0]  # Initial temperature
T_ext = 25.0 + 5 * np.sin(np.linspace(0, 10*np.pi, time_steps))
Q = np.random.normal(0, 0.1, time_steps)  # Small heat input

for i in range(1, time_steps):
    T_new = simple_rc_model(T[-1], T_ext[i], Q[i], R_true, C_true, dt)
    T.append(T_new)

T = np.array(T)

# Prepare data for NN: predict T[t+1] from T[t], T_ext[t+1], Q[t+1]
# We'll use a NN to learn the mapping, implicitly learning the parameters

X_data = []
Y_data = []
for i in range(len(T) - 1):
    X_data.append([T[i], T_ext[i+1], Q[i+1]])
    Y_data.append(T[i+1])

X_data = torch.tensor(X_data, dtype=torch.float32)
Y_data = torch.tensor(Y_data, dtype=torch.float32).view(-1, 1)

# Define NN for thermal prediction
class ThermalNN(nn.Module):
    def __init__(self):
        super(ThermalNN, self).__init__()
        self.fc1 = nn.Linear(3, 20)  # Input: T, T_ext, Q
        self.fc2 = nn.Linear(20, 20)
        self.fc3 = nn.Linear(20, 1)  # Output: next T

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

thermal_model = ThermalNN()
criterion = nn.MSELoss()
optimizer = optim.Adam(thermal_model.parameters(), lr=0.001)

# Train
num_epochs = 10  # Reduced
for epoch in range(num_epochs):
    outputs = thermal_model(X_data)
    loss = criterion(outputs, Y_data)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print(f'Epoch {epoch}, Loss: {loss.item():.6f}')  # Print every

# Test prediction
with torch.no_grad():
    predicted_T = thermal_model(X_data).numpy().flatten()

plt.figure(figsize=(10, 6))
plt.plot(T[:-1], label='True T')
plt.plot(predicted_T, label='Predicted T')
plt.xlabel('Time step')
plt.ylabel('Temperature')
plt.title('NN Prediction of Thermal Dynamics')
plt.legend()
plt.grid(True)
plt.savefig('thermal_nn_prediction.png')
plt.close()

# For parameter estimation, we could:
# 1. Train NN on data with known parameters
# 2. Use the trained NN as surrogate model
# 3. Optimize parameters by comparing surrogate predictions to real data

# Or, train NN to directly predict parameters from features of the data

# This is a starting point. For real parameter estimation, you'd need real building data
# and more sophisticated methods (e.g., Bayesian NN for uncertainty, physics-informed NN)

print("Basic NN tutorial completed. Check the plots for results.")
