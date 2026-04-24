# backend/evaluate.py
import torch
import sacrebleu
import pickle
import spacy
from translation_model import Encoder, Decoder, Attention, Seq2Seq
from datasets import load_dataset

nlp_de = spacy.load('de_core_news_sm')
def tokenize_de(text): return [t.text.lower() for t in nlp_de.tokenizer(text)]

DEVICE = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

def load_model():
    ckpt = torch.load('translation_model.pt', map_location=DEVICE)
    sv, tv = ckpt['src_vocab'], ckpt['trg_vocab']
    attn  = Attention(512)
    enc   = Encoder(len(sv), 256, 512, 2, 0.3)
    dec   = Decoder(len(tv), 256, 512, 2, 0.3, attn)
    model = Seq2Seq(enc, dec, DEVICE).to(DEVICE)
    model.load_state_dict(ckpt['model'])
    model.eval()
    return model, sv, tv, ckpt['inv_trg']

def translate(model, sentence, src_vocab, inv_trg, max_len=50):
    model.eval()
    tokens = [src_vocab['<sos>']]
    tokens += [src_vocab.get(t, src_vocab['<unk>'])
               for t in tokenize_de(sentence)[:max_len]]
    tokens += [src_vocab['<eos>']]
    src = torch.tensor(tokens).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        enc_out, hidden, cell = model.encoder(src)
    trg_idx = [2]   # <sos>
    for _ in range(max_len):
        tok = torch.tensor([trg_idx[-1]]).to(DEVICE)
        with torch.no_grad():
            output, hidden, cell = model.decoder(tok, hidden, cell, enc_out)
        pred = output.argmax(1).item()
        if pred == 3:   # <eos>
            break
        trg_idx.append(pred)
    return ' '.join([inv_trg.get(i, '<unk>') for i in trg_idx[1:]])

def bleu_score():
    model, sv, tv, inv_trg = load_model()
    test_data = load_dataset("Helsinki-NLP/opus-100", "de-en")['test']
    hyps, refs = [], []
    for item in list(test_data)[:300]:
        hyp = translate(model, item['translation']['de'], sv, inv_trg)
        hyps.append(hyp)
        refs.append(item['translation']['en'])
    score = sacrebleu.corpus_bleu(hyps, [refs])
    print(f"BLEU Score: {score.score:.2f}")
    return score.score

if __name__ == '__main__':
    bleu_score()