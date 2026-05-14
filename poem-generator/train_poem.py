import torch
from model import PoemGPT

# --------------------
# Hyperparameters
# --------------------
batch_size = 16
block_size = 256
max_iters = 10000
eval_interval = 500
learning_rate = 3e-4
device = "cuda" if torch.cuda.is_available() else "cpu"
eval_iters = 100
n_embd = 128
n_head = 4
n_layer = 4
dropout = 0.2

torch.manual_seed(1337)

# --------------------
# Load poem text
# --------------------
with open("data.txt", "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}


def encode(s):
    return [stoi[c] for c in s if c in stoi]


def decode(l):
    return "".join([itos[i] for i in l])


data = torch.tensor(encode(text), dtype=torch.long)

n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

# Save vocabulary for generate.py
torch.save({
    "stoi": stoi,
    "itos": itos,
    "vocab_size": vocab_size,
}, "vocab.pt")


# --------------------
# Data loader
# --------------------
def get_batch(split):
    source = train_data if split == "train" else val_data
    ix = torch.randint(len(source) - block_size, (batch_size,))
    x = torch.stack([source[i:i + block_size] for i in ix])
    y = torch.stack([source[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(split)
            logits, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


# --------------------
# Transformer model
# --------------------
model = PoemGPT(
    vocab_size=vocab_size,
    block_size=block_size,
    n_embd=n_embd,
    n_head=n_head,
    n_layer=n_layer,
    dropout=dropout,
    device=device
).to(device)

print(f"Using device: {device}")
print(f"Vocabulary size: {vocab_size}")
print(f"Training characters: {len(train_data):,}")
print(f"Validation characters: {len(val_data):,}")
print(f"Model has {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters")

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
best_val_loss = float("inf")

# --------------------
# Training loop
# --------------------
for iteration in range(max_iters):
    if iteration % eval_interval == 0:
        losses = estimate_loss()
        print(
            f"step {iteration}: "
            f"train loss {losses['train']:.4f}, "
            f"val loss {losses['val']:.4f}"
        )

        if losses["val"] < best_val_loss:
            best_val_loss = losses["val"]
            torch.save(model.state_dict(), "poem_gpt_model_best.pt")
            print("Saved new best model as poem_gpt_model_best.pt")

    xb, yb = get_batch("train")
    logits, loss = model(xb, yb)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# Save final model too
torch.save(model.state_dict(), "poem_gpt_model_final.pt")
print("Final model saved as poem_gpt_model_final.pt")
