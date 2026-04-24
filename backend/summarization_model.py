# backend/summarization_model.py
# Uses a pre-trained transformer (T5) via HuggingFace for a robust demo
# Install: pip install transformers sentencepiece

from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch

class Summarizer:
    def __init__(self, model_name='t5-small'):
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.model     = T5ForConditionalGeneration.from_pretrained(model_name)
        self.model.eval()

    def summarize(self, text, max_length=150, min_length=30):
        input_ids = self.tokenizer.encode(
            "summarize: " + text,
            return_tensors='pt', max_length=512, truncation=True)
        with torch.no_grad():
            summary_ids = self.model.generate(
                input_ids,
                max_length=max_length, min_length=min_length,
                num_beams=4, early_stopping=True)
        return self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)