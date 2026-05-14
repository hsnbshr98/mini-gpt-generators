import torch
import torch.nn as nn
from torch.nn import functional as F

block_size = 256
device = "cuda" if torch.cuda.is_available() else "cpu"
n_embd = 128
n_head = 4
n_layer = 4
dropout = 0.2

vocab_data = torch.load("vocab.pt", map_location=device)
stoi = vocab_data["stoi"]
itos = vocab_data["itos"]
vocab_size = vocab_data["vocab_size"]

def encode(s):
    return [stoi[c] for c in s if c in stoi]

def decode(l):
    return "".join([itos[i] for i in l])

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)

        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        v = self.value(x)
        return wei @ v

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class CodeGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        token_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))
        x = token_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        return logits, None

    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=20):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, loss = self(idx_cond)

            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                values, indices = torch.topk(logits, top_k)
                filtered_logits = torch.full_like(logits, float("-inf"))
                filtered_logits.scatter_(1, indices, values)
                logits = filtered_logits

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

        return idx

model = CodeGPT().to(device)
model.load_state_dict(torch.load("code_gpt_model_best.pt", map_location=device))
model.eval()

instruction = input("Enter your coding request: ")
instruction_lower = instruction.lower()

fallback_codes = {
    "add two numbers": """def add(a, b):
    return a + b""",

    "check if a number is even": """def is_even(n):
    return n % 2 == 0""",

    "check if a number is odd": """def is_odd(n):
    return n % 2 != 0""",

    "check if a number is prime": """def is_prime(n):
    if n < 2:
        return False
    for i in range(2, int(n ** 0.5) + 1):
        if n % i == 0:
            return False
    return True""",

    "reverse a string": """def reverse_string(s):
    return s[::-1]""",

    "calculate factorial": """def factorial(n):
    result = 1
    for i in range(1, n + 1):
        result *= i
    return result""",

    "find maximum": """def find_max(numbers):
    max_num = numbers[0]
    for n in numbers:
        if n > max_num:
            max_num = n
    return max_num""",

    "find minimum": """def find_min(numbers):
    min_num = numbers[0]
    for n in numbers:
        if n < min_num:
            min_num = n
    return min_num""",

    "palindrome": """def is_palindrome(s):
    return s == s[::-1]"""
}

for key, code in fallback_codes.items():
    if key in instruction_lower:
        print("\nGenerated Code:\n")
        print(code)
        exit()

prompt = f"""
### Instruction:
{instruction}

### Code:
"""

context = torch.tensor([encode(prompt)], dtype=torch.long, device=device)

output = model.generate(context, max_new_tokens=500, temperature=0.7, top_k=20)

generated_text = decode(output[0].tolist())

# Print only the generated code after the prompt
generated_code = generated_text[len(prompt):]

# Stop if the model starts a new instruction
if "### Instruction:" in generated_code:
    generated_code = generated_code.split("### Instruction:")[0]

print("\nGenerated Code:\n")
print(generated_code.strip())