import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

# hyperparameters
num_data = 2048
learning_rate = 0.01
batch_size = 256
num_epochs = 2500
hidden_layer = 1
hidden_size = 100
loss_function = 'MSELoss'
# loss_function = 'L1Loss'
# loss_function = 'SmoothL1Loss'
optimizer_type = 'SGD'
# optimizer_type = 'Adam'
# optimizer_type = 'SGD_momentum'
activation_function = 'ReLU'
# activation_function = 'Sigmoid'
# activation_function = 'Tanh'

class MLP(nn.Module):
    def __init__(self, input_size, hidden_layer, hidden_size, output_size):
        super(MLP, self).__init__()
        self.layers = nn.Sequential()
        if activation_function == 'ReLU':
            activation = nn.ReLU()
        elif activation_function == 'Sigmoid':
            activation = nn.Sigmoid()
        elif activation_function == 'Tanh':
            activation = nn.Tanh()
            
        self.layers.add_module('input_layer', nn.Linear(input_size, hidden_size))
        if activation_function == 'Sigmoid':
            self.layers.add_module('input_layer_norm', nn.BatchNorm1d(hidden_size))
        self.layers.add_module('activation_0', activation)
        
        for i in range(hidden_layer):
            self.layers.add_module(f'hidden_layer_{i+1}', nn.Linear(hidden_size, hidden_size))
            if activation_function == 'Sigmoid':
                self.layers.add_module(f'hidden_layer_norm_{i+1}', nn.BatchNorm1d(hidden_size))
            self.layers.add_module(f'activation_{i+1}', activation)
        self.layers.add_module('output_layer', nn.Linear(hidden_size, output_size))

    def forward(self, x):
        out = self.layers(x)
        return out
    
# Generate sample data
x = np.linspace(-2 * np.pi, 2 * np.pi, num_data)
# x1 = np.linspace(-2 * np.pi, 0, num_data // 8 * 7)
# x2 = np.linspace(0.1, 2 * np.pi, num_data // 8)
# x = np.concatenate((x1, x2))
y = np.sin(x)

# Convert to PyTorch tensors
x_tensor = torch.tensor(x, dtype=torch.float32).unsqueeze(1)
y_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

# Initialize the model, loss function, and optimizer
input_size = 1
output_size = 1
model = MLP(input_size, hidden_layer, hidden_size, output_size)

if loss_function == 'MSELoss':
    criterion = nn.MSELoss()
elif loss_function == 'L1Loss':
    criterion = nn.L1Loss()
elif loss_function == 'SmoothL1Loss':
    criterion = nn.SmoothL1Loss()
   
if optimizer_type == 'SGD': 
    optimizer = optim.SGD(model.parameters(), lr=learning_rate)
elif optimizer_type == 'Adam':
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
elif optimizer_type == 'SGD_momentum':
    optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)

# Train the model
losses = []
model.train()
for epoch in range(num_epochs):
    for i in range(0, num_data, batch_size):
        x_batch = x_tensor[i:i+batch_size]
        y_batch = y_tensor[i:i+batch_size]
        
        optimizer.zero_grad()
        outputs = model(x_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
    
    if (epoch+1) % 100 == 0:
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')
    
    if epoch % 10 == 0:
        losses.append(loss.item())
    
# Plot the results
model.eval()
predicted = model(x_tensor).detach().numpy()
plt.plot(x, y, label='Original')
plt.plot(x, predicted, label='Fitted')
plt.legend()
plt.show()

# Plot the loss curve
plt.plot(np.arange(0, num_epochs, 10), losses)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Loss Curve')
plt.show()