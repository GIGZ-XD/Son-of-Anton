import unittest
from anton.data.tokenizer import Tokenizer

class TestTokenizer(unittest.TestCase):

    def setUp(self):
        self.corpus = "Hello, Son of Anton GPT!"
        self.tokenizer = Tokenizer()
        self.tokenizer.build_vocab_from_text(self.corpus)

    def test_vocab_building(self):
        # 4 special tokens + unique chars in corpus
        expected_unique = len(set(self.corpus)) + 4
        self.assertEqual(self.tokenizer.vocab_size, expected_unique)

    def test_encoding_decoding_roundtrip(self):
        original_text = "Hello"
        token_ids = self.tokenizer.encode(original_text)
        decoded_text = self.tokenizer.decode(token_ids)
        self.assertEqual(original_text, decoded_text)

    def test_special_tokens(self):
        text = "Anton"
        token_ids = self.tokenizer.encode(text, add_special_tokens=True)
        self.assertEqual(token_ids[0], self.tokenizer.bos_id)
        self.assertEqual(token_ids[-1], self.tokenizer.eos_id)

    def test_unknown_character(self):
        # 'z' is not in 'Hello, Son of Anton GPT!' if not added, or pick unknown char
        unk_text = "⚡"
        token_ids = self.tokenizer.encode(unk_text)
        self.assertEqual(token_ids[0], self.tokenizer.unk_id)

if __name__ == "__main__":
    unittest.main()