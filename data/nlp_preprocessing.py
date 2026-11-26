import torch
import torch.nn as nn
from torchtyping import TensorType

# torch.tensor(python_list) returns a Python list as a tensor
class Solution:
    def tokenize(self, sentences: List[str]):
        vocabulary = set()
        for sentence in sentences:
            words = sentence.split()
            for w in words:
                vocabulary.add(w)

        return vocabulary

    def encode(self, vocabulary: Dict[str, int], sentence: str):
        encoding = []
        words = sentence.split()
        for w in words:
            encoding.append(vocabulary.get(w, -1))
        return encoding


    
    def get_dataset(self, positive: List[str], negative: List[str]) -> TensorType[float]:
        pos_vocab = self.tokenize(positive) 
        neg_vocab = self.tokenize(negative)
        vocabulary = pos_vocab | neg_vocab
        vocabulary = sorted(vocabulary)
        vocabulary = {v: k + 1 for k, v in enumerate(vocabulary)}

        var_len_tensors = []
        for pos_sentence in positive:
            pos_tensor = torch.tensor(self.encode(vocabulary, pos_sentence))
            var_len_tensors.append(pos_tensor)
        
        for neg_sentence in negative:
            neg_tensor = torch.tensor(self.encode(vocabulary, neg_sentence))
            var_len_tensors.append(neg_tensor)

        res = torch.nn.utils.rnn.pad_sequence(
            var_len_tensors,
            batch_first=True
        )

        return res






