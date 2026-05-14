import torch
from model import PoemGPT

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


model = PoemGPT(
    vocab_size=vocab_size,
    block_size=block_size,
    n_embd=n_embd,
    n_head=n_head,
    n_layer=n_layer,
    dropout=dropout,
    device=device
).to(device)

model.load_state_dict(torch.load("poem_gpt_model_best.pt", map_location=device))
model.eval()

prompt_text = input("Enter a poem title/theme: ").strip()

prompt = f"""=== POEM ===
Title: {prompt_text}
Poem:
"""

context = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
output = model.generate(context, max_new_tokens=800, temperature=0.8, top_k=30)

generated_text = decode(output[0].tolist())
generated_poem = generated_text[len(prompt):]

# Stop if the model reaches the end marker or starts a new poem.
for marker in ["=== END ===", "=== POEM ==="]:
    if marker in generated_poem:
        generated_poem = generated_poem.split(marker)[0]

print("\nGenerated Poem:\n")
print(generated_poem.strip())
