# backend/app.py
from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
from translation_model import Encoder, Decoder, Attention, Seq2Seq
from summarization_model import Summarizer
# Replace these lines at the top of app.py:
from evaluate import translate, load_model
model, SRC_VOCAB, TRG_VOCAB, INV_TRG = load_model()

# And update the /translate route:

app = Flask(__name__)
CORS(app)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load translation model
checkpoint = torch.load('translation_model.pt', map_location=DEVICE)
sv = checkpoint['src_vocab']
tv = checkpoint['trg_vocab']
attn  = Attention(512)
enc   = Encoder(len(sv), 256, 512, 2, 0.3)
dec   = Decoder(len(tv), 256, 512, 2, 0.3, attn)
trans_model = Seq2Seq(enc, dec, DEVICE).to(DEVICE)
trans_model.load_state_dict(checkpoint['model'])
trans_model.eval()

# Load summarizer
summarizer = Summarizer()

@app.route('/translate', methods=['POST'])
def translate_text():
    data = request.get_json()
    src  = data.get('text', '')
    if not src:
        return jsonify({'error': 'No text provided'}), 400
    result = translate(model, src, SRC_VOCAB, INV_TRG)
    return jsonify({'translation': result})

@app.route('/summarize', methods=['POST'])
def summarize_text():
    data = request.get_json()
    text = data.get('text', '')
    if not text:
        return jsonify({'error': 'No text provided'}), 400
    summary = summarizer.summarize(text)
    return jsonify({'summary': summary})

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})

if __name__ == '__main__':
    app.run(debug=True, port=5000)