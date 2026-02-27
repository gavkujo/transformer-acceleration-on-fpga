import torch
import torch.nn as nn
import torch.optim as optim
from model import CharTransformerLM
import numpy as np
import os
import collections

# ---------------------------
# Model & data parameters
# ---------------------------
BATCH_SIZE = 64  # Larger batch for more stable updates
EPOCHS = 1000  # More epochs for better training


# --- SentencePiece BPE integration ---
import sentencepiece as spm
DATA_DIR = '../data'
BPE_MODEL_PATH = os.path.join(DATA_DIR, 'bpe_spm.model')
sp = spm.SentencePieceProcessor(model_file=BPE_MODEL_PATH)
VOCAB_SIZE = sp.get_piece_size()
# ── Model dimensions (must match hls/charlm_attention.h) ──────────────────────
D_MODEL = 256   # MUST stay 256: matches synthesised HLS IP (D_MODEL=256)
N_HEADS = 8     # must stay 8 (D_HEAD = D_MODEL/N_HEADS = 32)
FFN_DIM = 512   # 2 × D_MODEL (standard)
MAX_SEQ = 64    # matches WINDOW_SIZE = 64 in HLS IP

def encode(s):
    return sp.encode(s.upper())

def decode(l):
    # Always output uppercase (in case BPE merges produce lowercase)
    return sp.decode(l).upper()

def load_and_map_data(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        lines = [l.strip() for l in f if l.strip() != '']
    ids = []
    for line in lines:
        ids.extend(sp.encode(line.upper()))
    return torch.tensor(ids, dtype=torch.long)

train_ids = load_and_map_data(os.path.join(DATA_DIR, 'wiki.train.raw'))
valid_ids = load_and_map_data(os.path.join(DATA_DIR, 'wiki.valid.raw'))
test_ids  = load_and_map_data(os.path.join(DATA_DIR, 'wiki.test.raw'))

def get_batch(data, seq_len, batch_size):
    idx = torch.randint(0, len(data) - seq_len - 1, (batch_size,))
    x = torch.stack([data[i:i+seq_len] for i in idx])
    y = torch.stack([data[i+1:i+seq_len+1] for i in idx])
    return x, y

# ---------------------------
# Character frequency check
# ---------------------------
counter = collections.Counter(train_ids.tolist())
total = sum(counter.values())
print("Token frequency distribution in training data:")
for i in range(VOCAB_SIZE):
    freq = counter.get(i, 0)
    print(f"Token {i}: {freq} ({freq/total:.2%})")
print("Total tokens:", len(train_ids))
print("First 2000 tokens:", repr(decode(train_ids[:2000].tolist())))

# ---------------------------
# Model setup
# ---------------------------
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = CharTransformerLM(VOCAB_SIZE, D_MODEL, N_HEADS, FFN_DIM, MAX_SEQ).to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

# ---------------------------
# Training loop
# ---------------------------
for epoch in range(1, EPOCHS + 1):
    model.train()
    last_loss = None
    for _ in range(200):  # batches per epoch
        x, y = get_batch(train_ids, MAX_SEQ, BATCH_SIZE)
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits.view(-1, VOCAB_SIZE), y.view(-1))
        loss.backward()
        optimizer.step()
        last_loss = loss.item()

    # Validation
    model.eval()
    with torch.no_grad():
        xval, yval = get_batch(valid_ids, MAX_SEQ, BATCH_SIZE)
        xval, yval = xval.to(device), yval.to(device)
        logits_val = model(xval)
        val_loss = criterion(logits_val.view(-1, VOCAB_SIZE), yval.view(-1)).item()

    print(f"Epoch {epoch}/{EPOCHS} | Train Loss: {last_loss:.4f} | Val Loss: {val_loss:.4f}")

    # Sample output
    if epoch % 5 == 0 or epoch == 1:
        def sample(model, prompt, length=100):
            model.eval()
            input_ids = torch.tensor([encode(prompt)], dtype=torch.long).to(device)
            output = input_ids
            temperature = 0.8
            top_k = 40
            unk_id = 0  # SentencePiece <unk> is usually 0

            for _ in range(length):
                logits = model(output)
                logits = logits[0, -1] / temperature

                # Force <unk> to be impossible
                logits[unk_id] = float('-inf')

                probs = torch.softmax(logits, dim=-1)

                # If sum of probs is zero (shouldn't happen), fallback to the most likely non-unk token
                if probs.sum() == 0:
                    next_id = torch.argmax(logits).item()
                    output = torch.cat([output, torch.tensor([[next_id]], device=device)], dim=1)
                    continue

                if top_k is not None:
                    # Get top-k tokens
                    topk_probs, topk_indices = torch.topk(probs, top_k)

                    # Check if <unk> is in the top-k and remove it
                    unk_pos = (topk_indices == unk_id).nonzero(as_tuple=True)[0]
                    if len(unk_pos) > 0:
                        # Remove the <unk> entry
                        mask = torch.ones(top_k, dtype=torch.bool, device=device)
                        mask[unk_pos] = False
                        topk_probs = topk_probs[mask]
                        topk_indices = topk_indices[mask]
                        # Renormalize
                        topk_probs = topk_probs / topk_probs.sum()

                    # Sample from the filtered top-k
                    next_id = topk_indices[torch.multinomial(topk_probs, 1).item()].item()
                else:
                    # Sample from full distribution (already zeroed <unk>)
                    next_id = torch.multinomial(probs, 1).item()

                output = torch.cat([output, torch.tensor([[next_id]], device=device)], dim=1)

            return decode(output[0].tolist())
        print("Sample:", repr(sample(model, 'hello world', 100)))

# ---------------------------
# Save weights
# ---------------------------
os.makedirs('../weights', exist_ok=True)
torch.save(model.state_dict(), '../weights/fp16.pth')
np.save('../weights/embed_table.npy', model.embed.weight.detach().cpu().float().numpy())
# Save non-quantised layer weights for export_weights.py
attn = model.transformer.layers[0].self_attn
W_in = attn.in_proj_weight.detach().cpu().float().numpy()  # [3*D_MODEL, D_MODEL]
np.save('../weights/WQ.npy', W_in[:D_MODEL, :])
np.save('../weights/WK.npy', W_in[D_MODEL:2*D_MODEL, :])
np.save('../weights/WV.npy', W_in[2*D_MODEL:, :])
np.save('../weights/WO.npy', attn.out_proj.weight.detach().cpu().float().numpy())
np.save('../weights/W1.npy', model.transformer.layers[0].linear1.weight.detach().cpu().float().numpy())
np.save('../weights/W2.npy', model.transformer.layers[0].linear2.weight.detach().cpu().float().numpy())
np.save('../weights/lm_head.npy', model.lm_head.weight.detach().cpu().float().numpy())
print("Saved all weights to ../weights/")
np.save('../weights/WO.npy', model.lm_head.weight.detach().cpu().numpy())