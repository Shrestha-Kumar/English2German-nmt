# English to German Neural Machine Translation (Seq2Seq + Attention)

This project implements an **English → German Neural Machine Translation system**
using a **custom-built Seq2Seq architecture with Luong-style Attention**, written
from scratch using PyTorch.

No high-level translation APIs or pretrained models are used.

---

## Model Architecture
- Encoder: Bidirectional GRU
- Decoder: GRU + Luong General Attention
- Embedding Size: 256
- Hidden Size: 512
- Number of Layers: 2
- Teacher Forcing with scheduled decay
- Beam Search decoding for inference

---

## Tokenization (Self-Made)
- Tokenizers are **built from scratch**
- Word-level tokenization
- Custom vocabulary construction
- Special tokens:
  - `<pad>`
  - `<sos>`
  - `<eos>`
  - `<unk>`
- Tokenizers and vocab mappings are saved using `joblib`

No external tokenizer libraries (BPE / SentencePiece) are used.

---

## Dataset
- English–German parallel corpus (CSV format)
- Sentences filtered by length
- Dataset is **excluded from version control** due to size constraints

---

## Training
```bash
python nlp.py
```

If trained weights already exist, the model is loaded automatically

Gradient clipping is used to stabilize training

Teacher forcing ratio decreases across epochs

## Inference

Example:

predict_sentence(
    "The man who saw me yesterday was wearing a red hat",
    model,
    device,
    tokens_en,
    vocab_trg
)

Beam search is used to reduce repetition and improve fluency.

## Notes

Model checkpoints, datasets, and tokenizer files are excluded from GitHub

Designed to run on limited GPU memory

Educational focus: understanding Seq2Seq, attention, and decoding strategies

## Author

Shrestha Kumar
