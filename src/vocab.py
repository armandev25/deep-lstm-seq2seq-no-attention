from collections import Counter

SPECIAL_TOKENS = ["<PAD>", "<SOS>", "<EOS>", "<UNK>"]

class Vocabulary:
    def __init__(self, max_size=30000):
        self.max_size = max_size
        self.word2idx = {}
        self.idx2word = {}
        self.freqs = Counter()

    def add_sentence(self, tokens):
        self.freqs.update(tokens)

    def build(self):
        words = [w for w, _ in self.freqs.most_common(self.max_size - len(SPECIAL_TOKENS))]
        all_words = SPECIAL_TOKENS + words

        self.word2idx = {w: i for i, w in enumerate(all_words)}
        self.idx2word = {i: w for w, i in self.word2idx.items()}

    def encode(self, tokens):
        return [self.word2idx.get(w, self.word2idx["<UNK>"]) for w in tokens]

    def __len__(self):
        return len(self.word2idx)
