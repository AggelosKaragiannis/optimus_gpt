import torch
import torch.nn as nn
from torch.nn import functional as F

# hyperparameters
batch_size = 64 # how many independent sequences will we process in parallel
block_size = 256 # The maximum context length for predictions
train_steps = 6000 
steps_between_evals = 500 # run evaluation after N training steps
learning_rate = 3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
batches_per_eval = 200 # amount of batches to average per evaluation
embd_dim = 384 # embedding dimension
num_heads = 6 # number of heads (64 dimensional head)
num_layer = 6 # number of blocks to be stacked
dropout = 0.2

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

# Split the data into training and validation to be able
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
    x,y = x.to(device), y.to(device) # load data into gpu

    return x,y

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ["train", "validation"]:
        losses = torch.zeros(batches_per_eval)
        for k in range(batches_per_eval):
            x, y = get_batch(split)
            logits, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

class Head(nn.Module):
    """One self-attention head"""

    def __init__(self, head_size:int):
        super().__init__()
        # Linear transformations without bias are used to perform multiplication with the Wk, Wq, Wv matrices and the
        # final token embeddings and create the key, query and value vectors used for attention.
        self.key = nn.Linear(embd_dim, head_size, bias=False)
        self.query = nn.Linear(embd_dim, head_size, bias=False)
        self.value = nn.Linear(embd_dim, head_size, bias=False)
        # Create lower triangular matrix and fill it with the value of 1
        self.register_buffer('tril',torch.tril(torch.ones(block_size,block_size)))
        self.dropout = nn.Dropout(dropout)

        
    def forward(self, input):
        B,T,C = input.shape
        k = self.key(input) # (B,T,head_size)
        q = self.query(input) # (B,T,head_size)
        # Compute the affinities - attention scores
        att_scores = q @ k.transpose(-2,-1) * C**-0.5 # (B,T,C) @ (B,C,T) = (B,T,T), C being the head dimension
        
        # Employ casual masking. Elements from att_scores that are in positions where the mask is True (the positions
        # where the elements of tril are 0, which in this case are the elements of the upper triangular portion) are
        # replaced with negative infinity. This way, after the application of softmax zero weight is applied to the 
        # future tokens so that they do not pass information to the past tokens and influence the predicitions. Also
        # called look-ahead masking or autoregressive masking.
        att_scores = att_scores.masked_fill(self.tril[:T,:T] == 0, float('-inf')) # type: ignore
        att_scores = F.softmax(att_scores, dim=-1) # (B,T,T)
        att_scores = self.dropout(att_scores)
        v = self.value(input) # (B,T,C)
        out = att_scores @ v # (B,T,T) @ (B,T,C) = (B,T,C)

        return out
    
class FeedForward(nn.Module):
    """Simple multilayer perceptron"""

    def __init__(self,embd_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embd_dim,4*embd_dim),
            nn.ReLU(),
            nn.Linear(4*embd_dim,embd_dim),
            nn.Dropout(dropout)
        )
    def forward(self,x):
        return self.net(x)
    
class Block(nn.Module):
    """Transformer block: self-attention followed by MLP"""

    def __init__(self, embd_dim, head_num):
        super().__init__()
        head_size = embd_dim//head_num
        self.self_attention = MultiHeadAttention(head_num, head_size)
        self.feedforward = FeedForward(embd_dim)
        self.ln1 = nn.LayerNorm(embd_dim)
        self.ln2 = nn.LayerNorm(embd_dim)
    def forward(self,x):
        # x + ... is a residual connection
        x = x + self.self_attention(self.ln1(x))
        x = x + self.feedforward(self.ln2(x))

        return x
        

class MultiHeadAttention(nn.Module):
            """parallel self-attention heads"""

            def __init__(self,num_heads,head_size):
                super().__init__()
                self.heads = nn.ModuleList(Head(head_size) for _ in range(num_heads))
                self.projection = nn.Linear(embd_dim,embd_dim)
                self.dropout = nn.Dropout(dropout)

            def forward(self,x):
                # Each head receives the same input but independently computes its own attention output. 
                # By concatenating the resulting vectors from all attention heads we get a vector with 
                # the same dimentionality as the original vector. However, the resulting vector is not
                # a representation but its components are different representations concatenated. The 
                # projection linear tranformation allows the model to learn how to combine the different 
                # attention perspectives into a unified representation.
                out = torch.cat([head(x) for head in self.heads], dim=-1)
                out = self.projection(out)
                out = self.dropout(out)
                return out

class GPTLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, embd_dim)
        self.pos_embedding_table = nn.Embedding(block_size,embd_dim)
        self.blocks = nn.Sequential(*[Block(embd_dim, num_heads) for _ in range(num_layer)])
        self.ln_final = nn.LayerNorm(embd_dim)
        self.lm_head = nn.Linear(embd_dim,vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape # extract number of positional tokens in current context window 

        # idx is (B,T) a tensor of integers
        token_embd = self.token_embedding_table(idx) # (B,T,embd_dim)
        pos_embd = self.pos_embedding_table(torch.arange(T, device=device))
        final_embd = token_embd + pos_embd
        final_embd = self.blocks(final_embd)
        final_embd = self.ln_final(final_embd)
        logits = self.lm_head(final_embd) # (B,T,vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T,C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits,targets)

        return logits, loss
    
    def generate(self, idx, max_new_tokens):
        # idx is a (B,T) array
        for _ in range(max_new_tokens):
            idx_crop = idx[:,-block_size:]
            # get the predictions
            logits, loss = self(idx_crop) # logits become (B,T,C). Since no targets where given for comparison loss becomes None
            # focus on the last time step since that is the next token prediction
            logits = logits[:,-1,:] # logits become (B,C)
            probs = F.softmax(logits, dim=-1) # get probabilities
            idx_next = torch.multinomial(probs, num_samples=1) # get one sample (B,1)
            idx = torch.cat((idx,idx_next), dim=1) #becomes (B,T+1)

        return idx
        
model = GPTLanguageModel()
model.to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(train_steps):
    # every time / steps_between_evals is a perfect division calculate the losses
    if iter % steps_between_evals == 0:
        losses = estimate_loss()
        print(f"step {iter:5d}: train loss {losses["train"]:.4f}, validation loss {losses["validation"]:.4f}")
    
    # sample a batch of data and targets
    x_batch, y_batch = get_batch("train")

    # evaluate the loss 
    logits, loss = model(x_batch, y_batch)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

idx = torch.zeros((1,1), dtype=torch.long, device=device) # create a new 1x1 tensor containing a new line character as the first input
undecoded_out = model.generate(idx,max_new_tokens=1000)[0].tolist()
decoded_out = decode(undecoded_out)
print(decoded_out)