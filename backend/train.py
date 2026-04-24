# backend/train.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from datasets import load_dataset
import spacy
from collections import Counter
import pickle
import time

# --- Tokenizers ---
nlp_de = spacy.load('de_core_news_sm')
nlp_en = spacy.load('en_core_web_sm')

def tokenize_de(text): return [t.text.lower() for t in nlp_de.tokenizer(text)]
def tokenize_en(text): return [t.text.lower() for t in nlp_en.tokenizer(text)]

# --- Load dataset ---
print("Loading dataset...")
dataset = load_dataset("Helsinki-NLP/opus-100", "de-en")
train_data = dataset['train'].select(range(50000))   # 50k samples for speed
val_data   = dataset['validation']

# --- Build vocabulary ---
def build_vocab(tokenizer, data, lang, min_freq=2):
    counter = Counter()
    for item in data:
        counter.update(tokenizer(item['translation'][lang]))
    vocab = {'<pad>': 0, '<unk>': 1, '<sos>': 2, '<eos>': 3}
    for word, freq in counter.items():
        if freq >= min_freq:
            vocab[word] = len(vocab)
    return vocab

print("Building vocabulary...")
SRC_VOCAB = build_vocab(tokenize_de, train_data, 'de')
TRG_VOCAB = build_vocab(tokenize_en, train_data, 'en')
INV_TRG   = {v: k for k, v in TRG_VOCAB.items()}

print(f"SRC vocab: {len(SRC_VOCAB)}, TRG vocab: {len(TRG_VOCAB)}")

# Save vocab
with open('vocab.pkl', 'wb') as f:
    pickle.dump({'src': SRC_VOCAB, 'trg': TRG_VOCAB}, f)

# --- Encode sentence ---
def encode(sentence, vocab, tokenizer, max_len=50):
    tokens = tokenizer(sentence)[:max_len]
    ids = [vocab['<sos>']]
    ids += [vocab.get(t, vocab['<unk>']) for t in tokens]
    ids += [vocab['<eos>']]
    return ids

# --- Collate ---
PAD = 0

def collate_fn(batch):
    src_batch, trg_batch = [], []
    for item in batch:
        src_batch.append(torch.tensor(
            encode(item['translation']['de'], SRC_VOCAB, tokenize_de)))
        trg_batch.append(torch.tensor(
            encode(item['translation']['en'], TRG_VOCAB, tokenize_en)))
    src_pad = nn.utils.rnn.pad_sequence(src_batch, padding_value=PAD, batch_first=True)
    trg_pad = nn.utils.rnn.pad_sequence(trg_batch, padding_value=PAD, batch_first=True)
    return src_pad, trg_pad

train_loader = DataLoader(list(train_data), batch_size=64,
                          shuffle=True, collate_fn=collate_fn)

# --- Model (same as before) ---
from translation_model import Encoder, Decoder, Attention, Seq2Seq

DEVICE     = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
INPUT_DIM  = len(SRC_VOCAB)
OUTPUT_DIM = len(TRG_VOCAB)

print(f"Training on: {DEVICE}")

attn  = Attention(512)
enc   = Encoder(INPUT_DIM,  256, 512, 2, 0.3)
dec   = Decoder(OUTPUT_DIM, 256, 512, 2, 0.3, attn)
model = Seq2Seq(enc, dec, DEVICE).to(DEVICE)

optimizer = optim.Adam(model.parameters())
criterion = nn.CrossEntropyLoss(ignore_index=PAD)

# --- Train ---
N_EPOCHS = 10
for epoch in range(N_EPOCHS):
    model.train()
    epoch_loss = 0
    for i, (src, trg) in enumerate(train_loader):
        src, trg = src.to(DEVICE), trg.to(DEVICE)
        optimizer.zero_grad()
        output = model(src, trg)
        output = output[:, 1:, :].reshape(-1, OUTPUT_DIM)
        trg    = trg[:, 1:].reshape(-1)
        loss   = criterion(output, trg)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        epoch_loss += loss.item()
        if i % 100 == 0:
            print(f"  Epoch {epoch+1} | Batch {i}/{len(train_loader)} "
                  f"| Loss: {loss.item():.4f}")
    print(f"Epoch {epoch+1} complete | Avg Loss: {epoch_loss/len(train_loader):.4f}")

torch.save({'model': model.state_dict(),
            'src_vocab': SRC_VOCAB,
            'trg_vocab': TRG_VOCAB,
            'inv_trg':   INV_TRG}, 'translation_model.pt')
print("Model saved to translation_model.pt")