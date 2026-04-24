# backend/continue_train.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from datasets import load_dataset
import spacy, time, os
from translation_model import Encoder, Decoder, Attention, Seq2Seq

nlp_de = spacy.load('de_core_news_sm')
nlp_en = spacy.load('en_core_web_sm')
def tokenize_de(text): return [t.text.lower() for t in nlp_de.tokenizer(text)]
def tokenize_en(text): return [t.text.lower() for t in nlp_en.tokenizer(text)]

# --- Load checkpoint ---
DEVICE = torch.device(
    'cuda' if torch.cuda.is_available() else
    'mps'  if torch.backends.mps.is_available() else
    'cpu'
)
print(f"Using device: {DEVICE}")
ckpt   = torch.load('translation_model.pt', map_location=DEVICE)

SRC_VOCAB = ckpt['src_vocab']
TRG_VOCAB = ckpt['trg_vocab']
INV_TRG   = ckpt['inv_trg']
PAD       = 0

# Safe load with fallbacks for old checkpoint format
START_EPOCH = ckpt.get('epoch', 10)
best_loss   = ckpt.get('loss', 999.0)
print(f"Resuming from epoch {START_EPOCH} | Best loss so far: {best_loss:.4f}")

# --- Rebuild model ---
attn  = Attention(512)
enc   = Encoder(len(SRC_VOCAB), 256, 512, 2, 0.3)
dec   = Decoder(len(TRG_VOCAB), 256, 512, 2, 0.3, attn)
model = Seq2Seq(enc, dec, DEVICE).to(DEVICE)
model.load_state_dict(ckpt['model'])

optimizer = optim.Adam(model.parameters(), lr=0.0003)  # lower LR for fine-tuning
criterion = nn.CrossEntropyLoss(ignore_index=PAD)

# --- Dataset ---
def encode(sentence, vocab, tokenizer, max_len=50):
    tokens = tokenizer(sentence)[:max_len]
    ids = [vocab['<sos>']]
    ids += [vocab.get(t, vocab['<unk>']) for t in tokens]
    ids += [vocab['<eos>']]
    return ids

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

dataset    = load_dataset("Helsinki-NLP/opus-100", "de-en")
train_data = dataset['train'].select(range(80000))   # more data this time
train_loader = DataLoader(list(train_data), batch_size=64,
                          shuffle=True, collate_fn=collate_fn)

# --- Continue training ---
OUTPUT_DIM = len(TRG_VOCAB)
N_EPOCHS   = 20   # train 20 more epochs

for epoch in range(N_EPOCHS):
    model.train()
    epoch_loss = 0
    start_time = time.time()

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
        if i % 200 == 0:
            elapsed = time.time() - start_time
            eta = (elapsed / (i+1)) * (len(train_loader) - i)
            print(f"  Epoch {START_EPOCH+epoch+1} | Batch {i}/{len(train_loader)}"
                  f" | Loss: {loss.item():.4f} | ETA: {eta:.0f}s")

    avg_loss   = epoch_loss / len(train_loader)
    mins, secs = divmod(int(time.time() - start_time), 60)
    print(f"\n{'='*55}")
    print(f"Epoch {START_EPOCH+epoch+1} | Avg Loss: {avg_loss:.4f} | Time: {mins}m {secs}s")
    print(f"{'='*55}\n")

    os.makedirs('checkpoints', exist_ok=True)
    checkpoint = {
        'epoch':     START_EPOCH + epoch + 1,
        'model':     model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'loss':      avg_loss,
        'src_vocab': SRC_VOCAB,
        'trg_vocab': TRG_VOCAB,
        'inv_trg':   INV_TRG
    }
    torch.save(checkpoint,
               f'checkpoints/model_epoch{START_EPOCH+epoch+1}_loss{avg_loss:.4f}.pt')
    print(f"Checkpoint saved.")

    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(checkpoint, 'translation_model.pt')
        print(f"Best model updated → loss: {best_loss:.4f}\n")