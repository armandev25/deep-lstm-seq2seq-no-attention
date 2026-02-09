from vocab import Vocabulary
from data_utils import load_parallel, save_encoded

RAW = "data/raw"
OUT = "data/processed"

MAX_VOCAB = 30000

print("Loading training data...")
train_src, train_tgt = load_parallel(
    f"{RAW}/en_train.txt",
    f"{RAW}/hi_train.txt"
)

print("Building vocabularies...")
src_vocab = Vocabulary(MAX_VOCAB)
tgt_vocab = Vocabulary(MAX_VOCAB)

for s in train_src:
    src_vocab.add_sentence(s)
for t in train_tgt:
    tgt_vocab.add_sentence(t)

src_vocab.build()
tgt_vocab.build()

print(f"Source vocab size: {len(src_vocab)}")
print(f"Target vocab size: {len(tgt_vocab)}")

print("Encoding and saving datasets...")

save_encoded(
    zip(train_src, train_tgt),
    src_vocab, tgt_vocab,
    f"{OUT}/train.src",
    f"{OUT}/train.tgt",
    reverse_source=True
)

valid_src, valid_tgt = load_parallel(
    f"{RAW}/en_validation.txt",
    f"{RAW}/hi_validation.txt"
)

save_encoded(
    zip(valid_src, valid_tgt),
    src_vocab, tgt_vocab,
    f"{OUT}/valid.src",
    f"{OUT}/valid.tgt",
    reverse_source=True
)

test_src, test_tgt = load_parallel(
    f"{RAW}/en_test.txt",
    f"{RAW}/hi_test.txt"
)

save_encoded(
    zip(test_src, test_tgt),
    src_vocab, tgt_vocab,
    f"{OUT}/test.src",
    f"{OUT}/test.tgt",
    reverse_source=True
)

# --------- SAVE VOCABULARIES ---------
def save_vocab(vocab, path):
    with open(path, "w", encoding="utf-8") as f:
        for idx in range(len(vocab)):
            f.write(vocab.idx2word[idx] + "\n")

save_vocab(src_vocab, "data/processed/src_vocab.txt")
save_vocab(tgt_vocab, "data/processed/tgt_vocab.txt")

print("Preprocessing complete.")
