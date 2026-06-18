import torch
from torch.amp.grad_scaler import GradScaler
from torch.amp.autocast_mode import autocast
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import os
import requests
from typing import Tuple, Optional, List

# --- 0. DATA ACQUISITION ---
def fetch_shakespeare():
    path = "shakespeare.txt"
    if not os.path.exists(path):
        print("📜 Fetching Tiny Shakespeare...")
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/refs/heads/master/data/tinyshakespeare/input.txt"
        r = requests.get(url)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(r.text)
    return open(path, 'r', encoding='utf-8').read()

# --- 1. ARCHITECTURE: RESIDUAL LAYER-NORM RNN ---

class ResidualLSTM(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(dim, dim, batch_first=True)
        self.ln = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        h: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            x: Input tensor of shape (batch, seq, dim)
            h: Optional tuple of (h_0, c_0) tensors
        Returns:
            A tuple containing (output_tensor, (h_n, c_n))
        """
        # out shape: (batch, seq, dim)
        # new_h: tuple of (h_n, c_n) each (num_layers, batch, dim)
        out, new_h = self.lstm(x, h)

        # Residual: x + Dropout(LayerNorm(LSTM_out))
        res = x + self.dropout(self.ln(out))

        return res, new_h


HiddenState = List[Tuple[torch.Tensor, torch.Tensor]]

class CharRNN(nn.Module):
    def __init__(self, vocab_size: int, dim: int = 512, n_layers: int = 3):
        super().__init__()
        self.n_layers, self.dim = n_layers, dim
        self.embedding = nn.Embedding(vocab_size, dim)
        self.layers = nn.ModuleList([ResidualLSTM(dim) for _ in range(n_layers)])
        self.fc = nn.Linear(dim, vocab_size)

        # Weight Tying
        self.fc.weight = self.embedding.weight

    def forward(
        self,
        x: torch.Tensor,
        hiddens: HiddenState
    ) -> Tuple[torch.Tensor, HiddenState]:
        x = self.embedding(x)
        new_hiddens: HiddenState = []

        for i, layer in enumerate(self.layers):
            # layer is a ResidualLSTM
            x, h = layer(x, hiddens[i])
            new_hiddens.append(h)

        return self.fc(x), new_hiddens
    @torch.jit.export
    def init_hidden(self, batch_size: int, device: torch.device) -> HiddenState:
        return [
            (torch.zeros(1, batch_size, self.dim).to(device),
             torch.zeros(1, batch_size, self.dim).to(device))
            for _ in range(self.n_layers)
        ]

# --- 2. DATA ENGINE ---
class DataEngine:
    def __init__(self, text:str, batch_size:int=64, seq_len:int=128):
        self.chars = sorted(set(text))
        self.char2int = {ch: i for i, ch in enumerate(self.chars)}
        self.int2char = {i: ch for i, ch in enumerate(self.chars)}
        self.encoded = np.array([self.char2int[ch] for ch in text])
        self.batch_size, self.seq_len = batch_size, seq_len
        self.device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    def get_batches(self):
        n_total = self.batch_size * self.seq_len
        n_batches = len(self.encoded) // n_total
        data = self.encoded[:n_batches * n_total].reshape((self.batch_size, -1))
        for n in range(0, data.shape[1], self.seq_len):
            x = data[:, n:n+self.seq_len]
            y = np.zeros_like(x)
            try:
                y[:, :-1], y[:, -1] = x[:, 1:], data[:, n+self.seq_len]
            except IndexError:
                y[:, :-1], y[:, -1] = x[:, 1:], data[:, 0]
            yield torch.as_tensor(x), torch.as_tensor(y)

# --- 3. TRAINING ENGINE ---
def train_model(engine: DataEngine, epochs: int = 20) -> CharRNN:
    model: nn.Module = CharRNN(len(engine.chars), dim=512, n_layers=3).to(engine.device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    scaler = GradScaler(device=engine.device.type, enabled=(engine.device.type != 'cpu'))
    criterion = nn.CrossEntropyLoss()

    for e in range(epochs):
        model.train()
        hiddens: HiddenState = model.init_hidden(engine.batch_size, engine.device)

        total_batches = len(engine.encoded) // (engine.batch_size * engine.seq_len)
        pbar = tqdm(engine.get_batches(), total=total_batches)

        for x_np, y_np in pbar:
            inputs = torch.as_tensor(x_np).to(engine.device)
            targets = torch.as_tensor(y_np).to(engine.device)

            hiddens = [(h.detach(), c.detach()) for h, c in hiddens]
            optimizer.zero_grad()

            # Autocast: float16 is the standard for Metal (MPS)
            dt = torch.float16 if engine.device.type == 'mps' else torch.bfloat16
            with autocast(device_type=engine.device.type, dtype=dt, enabled=(engine.device.type != 'cpu')):
                output, hiddens = model(inputs, hiddens)
                loss = criterion(output.reshape(-1, len(engine.chars)), targets.view(-1).long())

            scaler.scale(loss).backward() # type: ignore
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            scaler.step(optimizer)
            scaler.update()

            pbar.set_description(f"Epoch {e+1} Loss: {loss.item():.4f}")

        scheduler.step()
        # Preview after each epoch
        print(f"\n--- Sample ---\n{generate(model, engine, 'KING:', length=1000)}\n")

    return model
# --- 4. THE SELF-HEALING SAMPLER ---
def generate(model: CharRNN, engine:DataEngine, seed:str, length:int=200, temp:float=0.7):
    model.eval()
    tokens = [engine.char2int[c] for c in seed]
    hiddens = model.init_hidden(1, engine.device)
    input_token = torch.tensor([tokens]).to(engine.device)

    with torch.no_grad():
        for _ in range(length):
            output, hiddens = model(input_token, hiddens)
            logits = output[0, -1] / temp
            next_token = int(torch.multinomial(F.softmax(logits, dim=-1), 1).item())
            tokens.append(next_token)
            input_token = torch.tensor([[next_token]]).to(engine.device)

    return "".join([engine.int2char[t] for t in tokens])
# --- 5. MAIN ---
if __name__ == "__main__":
    import json

    text = fetch_shakespeare()
    engine = DataEngine(text, batch_size=128, seq_len=128)

    print(f"🚀 Training on device: {engine.device}")
    model = train_model(engine, epochs=100)

    scripted_model = torch.jit.script(model) # type: ignore

    vocab_payload = json.dumps(engine.chars)
    scripted_model.save("shakespeare_standalone.pt", _extra_files={'vocab.json': vocab_payload}) # type: ignore

    print("Saved to shakespeare_standalone.pt")


