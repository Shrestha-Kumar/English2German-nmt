import torch
import torch.optim as optim
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from torch import nn
import random
import joblib as jb
import os
import re
import time
import torch.nn.functional as F

# ======================= CONFIG =======================

batch = 64
emb_size = 256
hidden_size = 512
n_layers = 2
p = 0.6
learning_rate = 0.0005
N_EPOCHS = 11
CLIP = 1

device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(100)

# ======================= DATA =======================

if not os.path.exists("english_to_german.csv"):
    raise FileNotFoundError("Dataset not found")

df = pd.read_csv("english_to_german.csv", names=['en', 'de'], header=0)

MAX_LEN = 50
MIN_LEN = 1

def filter_sentences(df):

    mask = (
        (df['en'].str.split().str.len() <= MAX_LEN) &
        (df['en'].str.split().str.len() >= MIN_LEN) &
        (df['de'].str.split().str.len() <= MAX_LEN) &
        (df['de'].str.split().str.len() >= MIN_LEN)
    )

    return df[mask]

df = filter_sentences(df)

train_en = df['en']
train_de = df['de']

def preprocessing(sentence):

    sentence = sentence.lower()
    sentence = re.sub(r'([!?,.])', r' \1 ', sentence)
    sentence = re.sub(r'\s+', ' ', sentence)
    return sentence.strip()

train_en = train_en.apply(preprocessing)
train_de = train_de.apply(preprocessing)

# ======================= VOCAB =======================

if not os.path.exists("tokens_en.pkl"):

    vocab_en, vocab_de = [], []

    for sent in train_en:
        for w in sent.split():
            if w not in vocab_en:
                vocab_en.append(w)

    for sent in train_de:
        for w in sent.split():
            if w not in vocab_de:
                vocab_de.append(w)

    def build_vocab(vocab):
        tokens = {'<pad>': 0, '<sos>': 1, '<eos>': 2, '<unk>': 3}
        for w in vocab:
            if w not in tokens:
                tokens[w] = len(tokens)
        return tokens

    tokens_en = build_vocab(vocab_en)
    tokens_de = build_vocab(vocab_de)
    vocab_trg = {v: k for k, v in tokens_de.items()}

    jb.dump(tokens_en, 'tokens_en.pkl')
    jb.dump(tokens_de, 'tokens_de.pkl')
    jb.dump(vocab_trg, 'vocab_trg.pkl')

else:
    tokens_en = jb.load('tokens_en.pkl')
    tokens_de = jb.load('tokens_de.pkl')
    vocab_trg = jb.load('vocab_trg.pkl')

# ======================= ENCODING =======================

def enc_emb(sentence):
    out = [tokens_en.get(w, tokens_en['<unk>']) for w in sentence.split()]
    out.append(tokens_en['<eos>'])
    return out

def dec_emb(sentence):
    return [tokens_de['<sos>']] + [
        tokens_de.get(w, tokens_de['<unk>']) for w in sentence.split()
    ]

def dec_trg_emb(sentence):
    out = [tokens_de.get(w, tokens_de['<unk>']) for w in sentence.split()]
    out.append(tokens_de['<eos>'])
    return out

x = train_en.apply(enc_emb).tolist()
y = train_de.apply(dec_emb).tolist()
z = train_de.apply(dec_trg_emb).tolist()

# ======================= DATALOADER =======================

class customDataset(Dataset):

    def __init__(self, enc, dec, trg):
        self.enc = enc
        self.dec = dec
        self.trg = trg

    def __len__(self):
        return len(self.enc)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.enc[idx]),
            torch.tensor(self.dec[idx]),
            torch.tensor(self.trg[idx])
        )

def collate_fn(batch):

    src, dec, trg = zip(*batch)
    PAD_IDX = 0

    src = pad_sequence(src, batch_first=True, padding_value=PAD_IDX)
    dec = pad_sequence(dec, batch_first=True, padding_value=PAD_IDX)
    trg = pad_sequence(trg, batch_first=True, padding_value=PAD_IDX)

    return src, dec, trg

train_loader = DataLoader(
    customDataset(x, y, z),
    batch_size=batch,
    shuffle=True,
    drop_last=True,
    collate_fn=collate_fn
)

input_size = len(tokens_en)
output_size = len(tokens_de)

# ======================= MODEL =======================

class Encoder(nn.Module):

    def __init__(self, emb_size, hidden_size, input_size, n_layers, p):
        super().__init__()

        self.embedding = nn.Embedding(input_size, emb_size)
        self.rnn = nn.GRU(
            emb_size,
            hidden_size,
            num_layers=n_layers,
            bidirectional=True,
            batch_first=True,
            dropout=p
        )
        self.linear = nn.Linear(hidden_size * 2, hidden_size)

    def forward(self, x):

        # x : [batch_size,input_size]
        batch_size = x.shape[0]
        emb = self.embedding(x)
        out, hidden = self.rnn(emb)

        hidden = hidden.view(n_layers, 2, batch_size, hidden_size)
        hidden = torch.cat((hidden[:, 0], hidden[:, 1]), dim=2)
        hidden = torch.tanh(self.linear(hidden))

        return out, hidden

class Attention(nn.Module):

    def __init__(self, hidden_size):
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size * 2, bias=False)

    def forward(self, dec_hidden, enc_out):

        QW = self.linear(dec_hidden)
        energy = torch.bmm(QW, enc_out.transpose(1, 2))
        alphas = torch.softmax(energy, dim=-1)
        context = torch.bmm(alphas, enc_out)

        return context, alphas

class Decoder(nn.Module):

    def __init__(self, hidden_size, output_size, emb_size, n_layers, p):
        super().__init__()

        self.embedding = nn.Embedding(output_size, emb_size)
        self.rnn = nn.GRU(
            emb_size,
            hidden_size,
            num_layers=n_layers,
            batch_first=True,
            dropout=p
        )
        self.attn = Attention(hidden_size)
        self.fc = nn.Linear(hidden_size * 3, output_size)

    def forward(self, x, hidden, enc_out):

        emb = self.embedding(x)
        out, hidden = self.rnn(emb, hidden)
        context, alphas = self.attn(out, enc_out)
        pred = self.fc(torch.cat((out, context), dim=2))

        return pred, hidden, alphas

class seq2seq(nn.Module):

    def __init__(self, enc, dec, device):
        super().__init__()
        self.enc = enc
        self.dec = dec
        self.device = device

    def forward(self, src, dec_input, teacher_forcing_ratio=0.5):

        batch_size, trg_len = dec_input.shape
        vocab_size = self.dec.embedding.num_embeddings

        outputs = torch.zeros(batch_size, trg_len, vocab_size).to(self.device)
        enc_out, hidden = self.enc(src)

        input_step = dec_input[:, 0].unsqueeze(1)

        for t in range(trg_len):
            pred, hidden, _ = self.dec(input_step, hidden, enc_out)
            outputs[:, t] = pred.squeeze(1)

            if t < trg_len - 1:
                use_tf = random.random() < teacher_forcing_ratio
                top1 = pred.argmax(-1)
                input_step = (dec_input[:, t + 1] if use_tf else top1).unsqueeze(1)

        return outputs

# ======================= TRAIN / LOAD =======================

enc = Encoder(emb_size, hidden_size, input_size, n_layers, p).to(device)
dec = Decoder(hidden_size, output_size, emb_size, n_layers, p).to(device)
model = seq2seq(enc, dec, device).to(device)

optimizer = optim.Adam(model.parameters(), lr=learning_rate)
criterion = nn.CrossEntropyLoss(ignore_index=tokens_en['<pad>'])

if not os.path.exists("model2_weights.pth"):

    for epoch in range(N_EPOCHS):

        ratio = max(0, 1.0 - epoch / 10)
        model.train()
        epoch_loss = 0

        for src, dec_in, trg in train_loader:

            src, dec_in, trg = src.to(device), dec_in.to(device), trg.to(device)
            optimizer.zero_grad()

            out = model(src, dec_in, ratio)
            loss = criterion(out.reshape(-1, out.shape[-1]), trg.reshape(-1))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            optimizer.step()

            epoch_loss += loss.item()

        print(f"Epoch {epoch+1} | Loss: {epoch_loss/len(train_loader):.4f}")

    torch.save(model.state_dict(), "model2_weights.pth")

else:
    model.load_state_dict(torch.load("model2_weights.pth"))

# ======================= INFERENCE =======================

def predict_sentence(sentence, model, device, vocab_en, vocab_trg, max_len=50):

    model.eval()
    sentence = preprocessing(sentence)
    src = torch.LongTensor(enc_emb(sentence)).unsqueeze(0).to(device)

    with torch.no_grad():
        enc_out, hidden = model.enc(src)

    SOS = vocab_en['<sos>']
    EOS = vocab_en['<eos>']

    beams = [(0.0, [SOS], hidden)]
    completed = []

    for _ in range(max_len):
        candidates = []

        for score, seq, h in beams:

            if seq[-1] == EOS:
                completed.append((score, seq))
                continue

            inp = torch.LongTensor([[seq[-1]]]).to(device)
            out, h_new, _ = model.dec(inp, h, enc_out)
            probs = F.log_softmax(out.squeeze(), dim=0)

            topv, topi = probs.topk(3)

            for i in range(3):
                candidates.append((score + topv[i].item(), seq + [topi[i].item()], h_new))

        beams = sorted(candidates, key=lambda x: x[0], reverse=True)[:3]

    best = max(completed, key=lambda x: x[0])[1] if completed else beams[0][1]
    words = [vocab_trg.get(i, '<unk>') for i in best[1:-1]]

    return " ".join(words).capitalize()
