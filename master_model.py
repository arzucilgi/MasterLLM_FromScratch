import torch
import torch.nn as nn
from master_embedding import MasterEmbedding  


class MasterModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, context_length, device):
        super().__init__()

        self.embedding = MasterEmbedding(vocab_size, embedding_dim, context_length, device)
        self.device = device

    def forward(self, x: torch.Tensor):
        """
        x: DataLoader veya Tokenizer'dan gelen token id'leri (örneğin [12, 5, 9, ...])
        """
        x = self.embedding(x)
        x = self.lm_head(x)  # logits
        return x
