import torch
import torch.nn as nn
from torchtyping import TensorType

class Solution(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.linear = nn.Linear(28*28, 512)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.output = nn.Linear(512, 10)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, images: TensorType[float]) -> TensorType[float]:
        # Return the model's prediction to 4 decimal places
        torch.manual_seed(0)
        
        img_reshape = images.view(images.shape[0], -1)
        x = self.linear(img_reshape)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.output(x)
        print(x)
        x = self.sigmoid(x)
        return torch.round(x, decimals=4)
