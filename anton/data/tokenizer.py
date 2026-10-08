from typing import List, Dict, Union, Optional

class Tokenizer:
    """
    Pure Python/NumPy Tokenizer for Son of Anton GPT architecture.
    Handles vocabulary generation, encoding text to token IDs, decoding token IDs to text,
    and special tokens (<pad>, <unk>, <bos>, <eos>).
    """
    
    SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]

    def __init__(self, vocab: Optional[List[str]] = None):
        self.char_to_id: Dict[str, int] = {}
        self.id_to_char: Dict[int, str] = {}
        
        if vocab is not None:
            self.build_vocab(vocab)

    def build_vocab_from_text(self, text: str) -> None:
        """Constructs unique vocabulary character mappings from an input text corpus."""
        unique_chars = sorted(list(set(text)))
        full_vocab = self.SPECIAL_TOKENS + unique_chars
        self.build_vocab(full_vocab)

    def build_vocab(self, vocab_list: List[str]) -> None:
        """Populates bidirectional mapping lookup tables from a list of tokens/characters."""
        self.char_to_id = {char: idx for idx, char in enumerate(vocab_list)}
        self.id_to_char = {idx: char for idx, char in enumerate(vocab_list)}

    @property
    def vocab_size(self) -> int:
        return len(self.char_to_id)

    @property
    def pad_id(self) -> int:
        return self.char_to_id["<pad>"]

    @property
    def unk_id(self) -> int:
        return self.char_to_id["<unk>"]

    @property
    def bos_id(self) -> int:
        return self.char_to_id["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.char_to_id["<eos>"]

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        """Converts raw string text into token IDs."""
        if not self.char_to_id:
            raise ValueError("Vocabulary has not been initialized. Call build_vocab or build_vocab_from_text first.")
        
        tokens = [self.char_to_id.get(char, self.unk_id) for char in text]
        if add_special_tokens:
            tokens = [self.bos_id] + tokens + [self.eos_id]
        return tokens

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        """Converts token IDs back into raw string text."""
        chars = []
        special_ids = {self.pad_id, self.unk_id, self.bos_id, self.eos_id}
        
        for token_id in ids:
            if skip_special_tokens and token_id in special_ids:
                continue
            chars.append(self.id_to_char.get(token_id, ""))
            
        return "".join(chars)