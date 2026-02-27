
import torch
from model import CharTransformerLM

import sentencepiece as spm
BPE_MODEL_PATH = '../data/bpe_spm.model'
sp = spm.SentencePieceProcessor(model_file=BPE_MODEL_PATH)
VOCAB_SIZE = sp.get_piece_size()
# Must match train.py and hls/charlm_attention.h
D_MODEL = 256
N_HEADS = 8
FFN_DIM = 512
MAX_SEQ = 64

import os

model = CharTransformerLM(VOCAB_SIZE, D_MODEL, N_HEADS, FFN_DIM, MAX_SEQ)
model.load_state_dict(torch.load('../weights/fp16.pth'))
model.eval()

def encode(s):
    return sp.encode(s.upper())

def decode(l):
    return sp.decode(l)

def generate(prompt, length=100):
    input_ids = torch.tensor([encode(prompt)], dtype=torch.long)
    output = input_ids
    temperature = 0.8
    top_k = 40
    unk_id = 0  # SentencePiece <unk> is usually 0
    for _ in range(length):
        logits = model(output)
        logits = logits[0, -1] / temperature
        # Prevent sampling <unk> by setting its logit to -inf
        logits[unk_id] = float('-inf')
        probs = torch.softmax(logits, dim=-1)
        if top_k is not None:
            topk_probs, topk_indices = torch.topk(probs, top_k)
            # Remove <unk> if present in top_k
            if unk_id in topk_indices:
                unk_pos = (topk_indices == unk_id).nonzero(as_tuple=True)[0]
                # Set its prob to 0 and renormalize
                topk_probs[unk_pos] = 0
                topk_probs = topk_probs / topk_probs.sum()
            next_id = topk_indices[torch.multinomial(topk_probs, 1).item()].item()
        else:
            # If <unk> is top-1, pick next most likely
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            for idx in sorted_indices:
                if idx.item() != unk_id:
                    next_id = idx.item()
                    break
        output = torch.cat([output, torch.tensor([[next_id]], device=output.device)], dim=1)
    return decode(output[0].tolist())

if __name__ == "__main__":
    prompt = "YO BRO WHATS UPP"
    output = generate(prompt, length=100)
    print('Generated output (repr):', repr(output))
    # Also print output as indices for debugging
    input_ids = torch.tensor([encode(prompt)], dtype=torch.long)
    output_ids = encode(prompt)
    for _ in range(100):
        logits = model(torch.tensor([output_ids], dtype=torch.long))
        next_id = torch.argmax(logits[0, -1]).item()
        output_ids.append(next_id)
    print('Generated output indices:', output_ids)
