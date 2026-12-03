import math
import random
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, emb_dim, num_heads, dropout=0.1):
        super().__init__()

        assert emb_dim % num_heads == 0, "embedding dimension must be divisible by number of heads"
        self.head_dim = emb_dim // num_heads
        self.emb_dim = emb_dim
        self.num_heads = num_heads

        # 2 linear layers
        self.linear_qkv = nn.Linear(emb_dim, 3 * emb_dim)
        self.linear_out = nn.Linear(emb_dim,  emb_dim)

        # 2 dropout layers
        self.attention_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):

        q, k, v = self.linear_qkv(x).split(self.emb_dim, dim=-1)

        # multi-head splitting of the linearly projected outputs
        batch_size, seq_len, _ = x.shape # as hinted; batch_size and seq_len shouldn't be changed
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # perform matrix multiplication step with their transposed keys as per formula
        mult = (q @ k.transpose(-2, -1))
        key_out = mult / math.sqrt(self.head_dim)

        # mask key_out so each token can only attend to itself and previous tokens
        # use optional padding mask
        not_masked = torch.ones(seq_len, seq_len, dtype=bool, device=x.device).tril() # tril keeps the lower triangle, including the diagonal
        if mask is not None:
            not_masked = not_masked & mask.bool()
        # masked_fills where the condition is true, so we need "~" to flip the mask
        key_out = key_out.masked_fill(~not_masked, float("-inf"))

        # perform the softmax step to correct dimension
        attention = F.softmax(key_out, dim=-1)

        # apply attention dropout to the result
        attention = self.attention_dropout(attention)

        # matrix multiply with values
        output = attention @ v

        # reshape to fit the input of the output layer
        output = output.transpose(1,2) # makes it (4, 80, 4, 16)

        # still need to join baack together
        # contiguous needed, as view does not work on transposed tensors
        output = output.contiguous().view(batch_size, seq_len, self.emb_dim) # now (4, 80, 64)

        # pass it throgh the output layer and apply output dropout
        output = self.linear_out(output)
        output = self.output_dropout(output)


        return output

    
class TransformerBlock(nn.Module):
    def __init__(self, emb_dim, num_heads, dropout):
        super().__init__()

        self.mha = MultiHeadAttention(emb_dim, num_heads, dropout)

        # two Layer Normalisation
        self.layer_norm1 = nn.LayerNorm(emb_dim, eps=1e-5)
        self.layer_norm2 = nn.LayerNorm(emb_dim, eps=1e-5)

        # hidden dimension as defined
        forward_dim = 4 * emb_dim

        # set up the feedforward network as defined
        self.ffn = nn.Sequential(
            nn.Linear(emb_dim, forward_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(forward_dim, emb_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, mask=None):

        # normalise input using first layer norm
        temp = self.layer_norm1(x)

        # run it through the multi-head attention together with the mask
        temp = self.mha(temp, mask)

        # build skip-connection by adding the original input back to the output of multi-head attention
        x = x + temp

        # normalise using second layer norm
        temp = self.layer_norm2(x)

        # put it through FFN
        temp = self.ffn(temp)

        # another skip-connection by adding the result from the previous skip-connection to the output of the FFN
        x = x + temp

        return x


def initialize_gpt2_weights(model):
    def initialize_module(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    model.apply(initialize_module)

    # two residual branches per transformer block
    residual_std = 0.02 / math.sqrt(2 * len(model.layers))
    for layer in model.layers:
        nn.init.normal_(layer.mha.linear_out.weight, mean=0.0, std=residual_std)
        nn.init.normal_(layer.ffn[2].weight, mean=0.0, std=residual_std)

class GPT2(nn.Module):
    def __init__(
        self,
        vocab_size,
        emb_dim=768,
        num_layers=12,
        num_heads=12,
        dropout=0.1,
        max_len=1024,
    ):
        super().__init__()

        # define token level embeddings
        self.token_embeddings = nn.Embedding(vocab_size, emb_dim)

        # define learned absolute position embeddings
        self.position_embeddings = nn.Embedding(max_len, emb_dim)

        # droupout layer
        self.dropout = nn.Dropout(dropout)

        # instantiate transformer blocks corresponding to number of layers inside the module list
        self.layers = nn.ModuleList(
            [TransformerBlock(emb_dim, num_heads, dropout) for i in range(num_layers)]
        )

        # final layer normalisation after last block
        self.layer_norm = nn.LayerNorm(emb_dim, eps=1e-5)

        # linear output layer without bias
        self.output = nn.Linear(emb_dim, vocab_size, bias=False)

        # call the weight initialiser function
        initialize_gpt2_weights(self)

        # output layer should share  its weight parameter with the token embeddings (weight tying)
        # both layers should use the same parameters, so updates from either affect both
        self.output.weight = self.token_embeddings.weight

    def forward(self, x, mask=None):

        # note: input has dimensions of batch_size, seq_len
        batch_size, seq_len = x.shape

        # create input to position embeddings
        positions = torch.arange(seq_len, device=x.device)

        # run input through the token embeddings
        temp1 = self.token_embeddings(x)

        # run the above through position embeddings
        temp2 = self.position_embeddings(positions)

        # sum the two above
        input = temp1 + temp2

        # apply dropout -> input for first transformer
        input = self.dropout(input)

        # loop through all layers (use padding mask)
        for layer in self.layers:
            input = layer(input, mask)

        # run last output through final layer normalisation
        input = self.layer_norm(input)

        # run normalised output through the linear output layer
        logits = self.output(input)

        # return logits (batch_size, seq_len, vocab_size)
        return logits
