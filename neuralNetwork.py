#✨Worked with Tribhuvani Ayyagari, Naga Gunukula, and Nikitha Rambothula✨

import torch
import torch.nn as nn
import torch.optim as optim

#training data: pairs of numbers & their sums
X = torch.tensor([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
    [2, 3],
    [4, 5],
    [10, 15]
], dtype=torch.float32)

y = torch.tensor([
    0,
    1,
    1,
    2,
    5,
    9,
    25
], dtype=torch.float32).view(-1, 1)

# define a linear model
model = nn.Linear(2, 1)  #input size=2 output_size=1

#loss function and optimizer
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

#the actual training (loop)
epochs = 5000
for epoch in range(epochs):
    #forward pass
    y_pred = model(X)
    #compute loss
    loss = criterion(y_pred, y)
    #backward pass and optimization
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 500 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

#testing
test_input = torch.tensor([[7, 8]], dtype=torch.float32)
predicted_sum = model(test_input)
print(f"Predicted sum of 7 + 8: {predicted_sum.item():.2f}")
