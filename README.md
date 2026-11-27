# Developing a Neural Network Regression Model

## AIM
To develop a neural network regression model for the given dataset.

## THEORY
Regression problems involve predicting a continuous output variable based on input features. Traditional linear regression models often struggle with complex patterns in data. Neural networks, specifically feedforward neural networks, can capture these complex relationships by using multiple layers of neurons and activation functions. In this experiment, a neural network model is introduced with a single linear layer that learns the parameters weight and bias using gradient descent.

## Neural Network Model
<img width="910" height="962" alt="685893622-65596216-e6d4-4a56-b5f2-d719d1f7a278" src="https://github.com/user-attachments/assets/56fad722-8ca8-4bc6-9c10-f3082900f108" />


## DESIGN STEPS
### STEP 1: Generate Dataset

Create input values  from 1 to 50 and add random noise to introduce variations in output values .

### STEP 2: Initialize the Neural Network Model

Define a simple linear regression model using torch.nn.Linear() and initialize weights and bias values randomly.

### STEP 3: Define Loss Function and Optimizer

Use Mean Squared Error (MSE) as the loss function and optimize using Stochastic Gradient Descent (SGD) with a learning rate of 0.001.

### STEP 4: Train the Model

Run the training process for 100 epochs, compute loss, update weights and bias using backpropagation.

### STEP 5: Plot the Loss Curve

Track the loss function values across epochs to visualize convergence.

### STEP 6: Visualize the Best-Fit Line

Plot the original dataset along with the learned linear model.

### STEP 7: Make Predictions

Use the trained model to predict  for a new input value .

## PROGRAM

### Name : SHUSHRUTH M

### Register Number: 212225243002

```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------
# STEP 1 : Generate Dataset
# -------------------------------

np.random.seed(42)
torch.manual_seed(42)

x = np.arange(1, 51)
noise = np.random.randn(50) * 5
y = 3 * x + 10 + noise

# Convert to tensors
x_train = torch.tensor(x, dtype=torch.float32).view(-1, 1)
y_train = torch.tensor(y, dtype=torch.float32).view(-1, 1)

# -------------------------------
# Display Dataset
# -------------------------------

print("Generated Dataset")
print("-------------------------------")
print(" X\tY")

for i in range(len(x)):
    print(f"{x[i]}\t{y[i]:.2f}")

plt.figure(figsize=(6,4))
plt.scatter(x, y, color="blue")
plt.title("Generated Dataset")
plt.xlabel("Input")
plt.ylabel("Output")
plt.grid(True)
plt.show()

# -------------------------------
# STEP 2 : Define Neural Network
# -------------------------------

class Model(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return self.linear(x)

# -------------------------------
# STEP 3 : Initialize Model
# -------------------------------

model = Model(1, 1)

criterion = nn.MSELoss()

optimizer = optim.SGD(model.parameters(), lr=0.001)

# -------------------------------
# STEP 4 : Train Model
# -------------------------------

epochs = 100

losses = []

for epoch in range(epochs):

    prediction = model(x_train)

    loss = criterion(prediction, y_train)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    losses.append(loss.item())

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1:3d}  Loss = {loss.item():.4f}")

# -------------------------------
# STEP 5 : Plot Loss Curve
# -------------------------------

plt.figure(figsize=(6,4))
plt.plot(losses, color="red")
plt.title("Training Loss Vs Iteration")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.show()

# -------------------------------
# STEP 6 : Best Fit Line
# -------------------------------

predicted = model(x_train).detach().numpy()

plt.figure(figsize=(6,4))
plt.scatter(x, y, label="Actual Data")
plt.plot(x, predicted, color="red", linewidth=2, label="Best Fit Line")
plt.title("Best Fit Line")
plt.xlabel("Input")
plt.ylabel("Output")
plt.legend()
plt.grid(True)
plt.show()

# -------------------------------
# STEP 7 : Predict New Sample
# -------------------------------

sample = torch.tensor([[60.0]])

prediction = model(sample)

print("\n-------------------------------")
print("New Sample Prediction")
print("-------------------------------")
print("Input :", sample.item())
print("Predicted Output :", prediction.item())

# -------------------------------
# Final Learned Parameters
# -------------------------------

print("\nLearned Weight :", model.linear.weight.item())
print("Learned Bias   :", model.linear.bias.item())


```

### Dataset Information

<img width="506" height="362" alt="684528513-3d52c1a1-7c8d-45cb-902b-5d5fc82ca742 (1)" src="https://github.com/user-attachments/assets/a17f0a0b-abda-4365-aeff-04e40870ae52" />


### OUTPUT
  ### Training Loss Vs Iteration Plot :
  <img width="506" height="362" alt="684528513-3d52c1a1-7c8d-45cb-902b-5d5fc82ca742" src="https://github.com/user-attachments/assets/6a65434b-6014-4077-84f4-acfe650313cb" />

  ### Best Fit line plot :
<img width="512" height="365" alt="684528768-7ab9cd04-a39a-4c2e-b2be-0acaec155787 (1)" src="https://github.com/user-attachments/assets/eab3962f-e26f-4ae2-8105-aaea417b19d9" />


### New Sample Data Prediction
<img width="506" height="365" alt="684528945-59d86302-a195-4a28-ab77-8b0c7a6abad3" src="https://github.com/user-attachments/assets/9316c193-27d0-43e7-b006-ed717e87962c" />


## RESULT
Thus, a neural network regression model was successfully developed and trained using PyTorch.
