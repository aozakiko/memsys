"""Local Hugging Face tokenizer.json budget counter; no remote access.

The caller must supply the answering model's tokenizer to claim model-specific
budgets. This class counts exactly the string supplied, without a chat wrapper
or implicit special tokens. Prompt/control overhead must be budgeted separately.
"""
from pathlib import Path
import hashlib
import json


class HuggingFaceTokenizer:
    def __init__(self, model_path):
        from tokenizers import Tokenizer
        path = Path(model_path).resolve()
        tokenizer_path = path if path.is_file() else path / 'tokenizer.json'
        if not tokenizer_path.is_file():
            raise FileNotFoundError(f'Local tokenizer not found: {tokenizer_path}')
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        # Persisted tokenizer configs may include truncation. Budget counting
        # must never silently truncate the material being measured.
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.sha256 = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
        self.name = f'hf_tokenizer_json:{self.sha256[:16]}:no_special_tokens'
        self.path = tokenizer_path

    def encode(self, text):
        return self.tokenizer.encode(str(text), add_special_tokens=False).ids

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    def diagnostics(self):
        return dict(name=self.name, tokenizer_sha256=self.sha256,
                    special_tokens=False, truncation=False, padding=False,
                    scope='provided_string_only_not_full_chat_prompt')
