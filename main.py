import torch
from blm import BigramLanguageModel

class BigramTrainer:
    def __init__(self, input_file="input.txt", batch_size=32, context_length=8, n_embd=32, max_steps=1000):
        # Hyperparameters for training (BTC format).
        self.B = batch_size  # Batch size (number of sequences processed in parallel)
        self.T = context_length  # Context length (tokens per sequence)
        self.n_embd = n_embd  # Embedding dimension (size of token vectors)
        self.max_steps = max_steps

        # Read the input text file.
        with open(input_file) as file:
            text = file.read()

        # Build vocabulary.
        chars = sorted(list(set(text)))

        self.stoi = {c: i for i, c in enumerate(chars)}
        self.itos = {i: c for i, c in enumerate(chars)}

        def encode(s: str) -> list[int]:
            return list(map(self.stoi.__getitem__, s))

        def decode(ids: list[int]) -> str:
            return "".join(map(self.itos.__getitem__, ids))

        self.encode = encode
        self.decode = decode

        self.data = torch.tensor(encode(text), dtype=torch.long)

        n = int(0.9 * len(self.data))
        self.train_data = self.data[:n]
        self.val_data = self.data[n:]

        self.model = BigramLanguageModel(len(chars), self.T, self.n_embd)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)

    def get_batch(self, split: str):
        data = self.train_data if split == "train" else self.val_data

        # sample B starting positions
        ix = torch.randint(len(data) - self.T, (self.B,))

        # (B, T)
        x = torch.stack([data[i : i + self.T] for i in ix])
        y = torch.stack([data[i + 1 : i + self.T + 1] for i in ix])

        return x, y

    def train(self):
        for step in range(self.max_steps):
            xb, yb = self.get_batch("train")

            logits, loss = self.model(xb, yb)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()

            print(f"Step {step}: loss = {loss.item():.4f}")

    def generate(self, max_new_tokens=100):
        return self.decode(self.model.generate(torch.zeros((1, 1), dtype=torch.long), max_new_tokens=max_new_tokens)[0].tolist())


if __name__ == "__main__":
    trainer = BigramTrainer()
    trainer.train()
    print(trainer.generate())