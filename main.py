import torch
from blm import BigramLanguageModel

# Hyperparameters for training (BTC format).
B = 32  # Batch size (number of sequences processed in parallel)
T = 8  # Context length (tokens per sequence)
n_embd = 32  # Embedding dimension (size of token vectors)

# Read the input text file.
with open("input.txt") as file:
    text = file.read()

# Build vocabulary.
chars = sorted(list(set(text)))

stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}


def encode(s: str) -> list[int]:
    return list(map(stoi.__getitem__, s))


def decode(ids: list[int]) -> str:
    return "".join(map(itos.__getitem__, ids))


data = torch.tensor(encode(text), dtype=torch.long)

n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]


def get_batch(split: str):
    data = train_data if split == "train" else val_data

    # sample B starting positions
    ix = torch.randint(len(data) - T, (B,))

    # (B, T)
    x = torch.stack([data[i : i + T] for i in ix])
    y = torch.stack([data[i + 1 : i + T + 1] for i in ix])

    return x, y


model = BigramLanguageModel(len(chars), T, n_embd)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

for step in range(1000):
    xb, yb = get_batch("train")

    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    print(f"Step {step}: loss = {loss.item():.4f}")


print(decode(model.generate(torch.zeros((1, 1), dtype=torch.long), max_new_tokens=100)[0].tolist()))
