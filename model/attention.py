import torch
import torch.nn as nn
from torchtyping import TensorType
import math

# 0. Instantiate the linear layers in the following order: Key, Query, Value.
# 1. Biases are not used in Attention, so for all 3 nn.Linear() instances, pass in bias=False.
# 2. torch.transpose(tensor, 1, 2) returns a B x T x A tensor as a B x A x T tensor.
# 3. This function is useful:
#    https://pytorch.org/docs/stable/generated/torch.nn.functional.softmax.html
# 4. Apply the masking to the TxT scores BEFORE calling softmax() so that the future
#    tokens don't get factored in at all.
#    To do this, set the "future" indices to float('-inf') since e^(-infinity) is 0.
# 5. To implement masking, note that in PyTorch, tensor == 0 returns a same-shape tensor 
#    of booleans. Also look into utilizing torch.ones(), torch.tril(), and tensor.masked_fill(),
#    in that order.
# class SingleHeadAttention(nn.Module):
    
#     def __init__(self, embedding_dim: int, attention_dim: int):
#         super().__init__()
#         torch.manual_seed(0)
        
#         self.Wq = nn.Linear(embedding_dim, attention_dim, bias=False)
#         self.Wk = nn.Linear(embedding_dim, attention_dim, bias=False)
#         self.Wv = nn.Linear(embedding_dim, attention_dim, bias=False)

    
#     def self_attention(self, query, key, value, mask = None):
#         # (B, S, A) -> (B, S, A) @ (B, A, S) -> (B, S, S)
#         d_model = query.shape[-1]
#         attention_scores_raw = query @ key.transpose(-2, -1) / math.sqrt(d_model)

#         if mask is not None:
#             attention_scores_raw.masked_fill_(mask, float('-inf'))

#         attention_scores = torch.softmax(attention_scores_raw, dim=-1)
    
#         # (B, S, S) -> (B, S, A)
#         return torch.round(attention_scores @ value, decimals=4)

    
#     def forward(self, embedded: TensorType[float]) -> TensorType[float]:
#         # Return your answer to 4 decimal places
#         q = self.Wq(embedded)
#         k = self.Wk(embedded)
#         v = self.Wv(embedded)

#         seq_len = q.shape[1]
#         lower_triangular = torch.tril(torch.ones(seq_len, seq_len))
#         mask = lower_triangular == 0
#         return self.self_attention(q, k, v, mask)

import torch
import torch.nn as nn
from torchtyping import TensorType

class SingleHeadAttention(nn.Module):
    
    def __init__(self, embedding_dim: int, attention_dim: int):
        super().__init__()
        torch.manual_seed(0)
        self.key_gen = nn.Linear(embedding_dim, attention_dim, bias=False)
        self.query_gen = nn.Linear(embedding_dim, attention_dim, bias=False)
        self.value_gen = nn.Linear(embedding_dim, attention_dim, bias=False)
    
    def forward(self, embedded: TensorType[float]) -> TensorType[float]:
        k = self.key_gen(embedded)
        q = self.query_gen(embedded)
        v = self.value_gen(embedded)

        scores = q @ k.transpose(-2, -1) # @ is the same as torch.matmul()
        context_length, attention_dim = k.shape[1], k.shape[2]
        scores = scores / (attention_dim ** 0.5)

        lower_triangular = torch.tril(torch.ones(context_length, context_length))
        mask = lower_triangular == 0
        scores = scores.masked_fill_(mask, float('-inf'))
        scores = torch.softmax(scores, dim = 2)

        return torch.round(scores @ v, decimals=4)








