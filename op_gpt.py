import torch
import torch.nn as nn
from torch.nn import functional as F

# hyperparameters
batch_size = 4 # how many independent sequences will we process in parallel
block_size = 8 # The maximum context length for predictions
max_iters = 3000
eval_interval = 300
learning_rate = 1e-2
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200

torch.manual_seed(1337)

with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

vocab_chars = sorted(list(set(text)))
vocab_size = len(vocab_chars)

stoi = {} # string to integer
for i,char in enumerate(vocab_chars):
    stoi[char] = i

itos = {} # integer to string
for i,char in enumerate(vocab_chars):
    itos[i] = char

def encode(string:str) -> list[int]:
    """Given an input string output a list of integers"""

    result = []
    for c in string:
        result.append(stoi[c])
    return result

def decode(list:list[int]) -> str:
    """Given a list of integers output a string"""

    chars_out = []
    for i in list:
        chars_out.append(itos[i])

    return ''.join(chars_out)

data = torch.tensor(encode(text), dtype=torch.long) # wrap encoded text into a tensor

# Split the data into training and validation to be able wro
# to confirm if the model can generate Shakespeare-like text.
# Keep 90% of the data for training and the rest for validation

lim = int(0.9*len(data))
training_data = data[:lim]
validation_data = data[lim:]

def get_batch(split:str):
    """Generate a batch of data of the inputs (x) and the correct outputs (y)"""

    if split == "train":
        data = training_data
    else:
        data = validation_data

    ix = torch.randint(len(data) - block_size, (batch_size,)) # Create batch_size random offsets of block_size from dataset
    x = torch.stack([data[i:i+block_size] for i in ix]) # Stack each block_size row into a single input tensor
    y = torch.stack([data[i+1:i+block_size+1] for i in ix]) # Stack each block_size row shifted by one into a single output tensor

    return x,y

class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

        def forward(self, idx, targets):

            #idx and targets are both (B,T) tensor of integers
            logits = self.token_embedding_table(idx) # (B,T,C)

            return logits
        