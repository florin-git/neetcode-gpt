import torch
from typing import List, Tuple

class Solution:
    def build_vocabulary(self, ds):
        strs = ds.split()
        strs = set(strs)
        vocabulary = {}
        for idx, s in enumerate(s):
            vocabulary[s] = idx

        self.vocabulary = vocabulary


    def batch_loader(self, raw_dataset: str, context_length: int, batch_size: int) -> Tuple[List[List[str]]]:
        # You must start by generating batch_size different random indices in the appropriate range
        # using a single call to torch.randint()
        torch.manual_seed(0)

        # (batch_size, context_len)
        strs = raw_dataset.split()
        encoded = strs
        # encoded = [self.vocabulary[s] for s in strs]
        # encoded_tensor = torch.tensor(encoded)

        # 0 8 2 1 2
        X = []
        Y = []
        starting_points = torch.randint(len(encoded) - context_length, (batch_size, 1))
        for start in starting_points:
            # assert len(encoded[start: start + context_length]) == context_length, "error"
            x = encoded[start: start + context_length]
            y = encoded[start + 1: start + context_length + 1]
            
            X.append(x)
            Y.append(y)

        return X, Y

