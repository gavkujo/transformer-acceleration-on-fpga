# Byte-Pair Encoding (BPE) Setup for basic_charlm

This guide will help you switch your char-level LM pipeline to BPE tokenization and scale your model for KR260 deployment.

## 1. Install Required Python Packages

```bash
pip install tokenizers sentencepiece
```

## 2. Prepare BPE Tokenizer

Run this script to train a BPE tokenizer on your corpus:

```python
# scripts/train_bpe_tokenizer.py
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors
import os

corpus_file = '../data/wiki.train.raw'
tokenizer_file = '../data/bpe_tokenizer.json'

# Train BPE tokenizer
tokenizer = Tokenizer(models.BPE())
trainer = trainers.BpeTrainer(vocab_size=256, min_frequency=2, show_progress=True)
tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()

with open(corpus_file, 'r', encoding='utf-8') as f:
    lines = [l.strip() for l in f if l.strip() != '']
    tokenizer.train_from_iterator(lines, trainer)

# Save tokenizer
tokenizer.save(tokenizer_file)
print(f"Saved BPE tokenizer to {tokenizer_file}")
```

## 3. Update PyTorch Pipeline to Use BPE

Edit train.py, model.py, infer.py to:
- Load tokenizer from bpe_tokenizer.json
- Tokenize input text to integer IDs
- Set VOCAB_SIZE=256

## 4. Update Model Config for KR260

Set:
- D_MODEL=256
- FFN_DIM=512
- N_HEADS=8
- MAX_SEQ=64 (or 128 if streaming/block-sparse)

## 5. Retrain Model

```bash
python train.py
```

## 6. Quantize and Export Weights

```bash
python quantize.py
```

## 7. Export BPE Tokenizer for FPGA

Copy bpe_tokenizer.json to the FPGA deployment folder.

## 8. Build HLS Kernels and Vivado Bitstream

```bash
cd fpga/scripts
bash build.sh  # or your Vivado build script
```

## 9. Deploy and Run Demo

```bash
python fpga/driver.py --bitstream fpga/transformer_kr260.bit --prompt "YOUR PROMPT" --length 120 --temperature 0.8
```

---

**Let me know if you want the code changes for train.py, model.py, and infer.py to use BPE, or if you want a full script for each step!**