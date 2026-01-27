import sentencepiece as spm
import os

DATA_DIR = '../data'
BPE_MODEL_PREFIX = os.path.join(DATA_DIR, 'bpe_spm')
VOCAB_SIZE = 1024  # or your desired vocab size

# Preprocess: convert all text to uppercase and save to a temp file
raw_path = os.path.join(DATA_DIR, 'wiki.train.raw')
upper_path = os.path.join(DATA_DIR, 'wiki.train.upper.raw')
with open(raw_path, 'r', encoding='utf-8') as fin, open(upper_path, 'w', encoding='utf-8') as fout:
    for line in fin:
        fout.write(line.strip().upper() + '\n')

# Train SentencePiece BPE model on the uppercased data
spm.SentencePieceTrainer.Train(
    input=upper_path,
    model_prefix=BPE_MODEL_PREFIX,
    vocab_size=VOCAB_SIZE,
    model_type='bpe',
    character_coverage=0.9995,
    bos_id=-1,
    eos_id=-1,
    unk_id=0
)

print(f"Trained SentencePiece BPE model saved as {BPE_MODEL_PREFIX}.model and .vocab (trained on uppercased text)")
