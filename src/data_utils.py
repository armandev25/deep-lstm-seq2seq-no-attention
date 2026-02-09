def tokenize(sentence):
    return sentence.lower().strip().split()


def reverse_tokens(tokens):
    return list(reversed(tokens))


def load_parallel(src_path, tgt_path):
    src_sentences = []
    tgt_sentences = []

    with open(src_path, encoding="utf-8") as src_f, open(tgt_path, encoding="utf-8") as tgt_f:
        for s, t in zip(src_f, tgt_f):
            s = s.strip()
            t = t.strip()
            if s and t:
                src_sentences.append(tokenize(s))
                tgt_sentences.append(tokenize(t))

    return src_sentences, tgt_sentences


def save_encoded(pairs, src_vocab, tgt_vocab, out_src, out_tgt, reverse_source=True):
    with open(out_src, "w", encoding="utf-8") as fs, open(out_tgt, "w", encoding="utf-8") as ft:
        for src_tokens, tgt_tokens in pairs:
            if reverse_source:
                src_tokens = reverse_tokens(src_tokens)

            src_ids = src_vocab.encode(src_tokens)
            tgt_ids = tgt_vocab.encode(tgt_tokens)

            fs.write(" ".join(map(str, src_ids)) + "\n")
            ft.write(" ".join(map(str, tgt_ids)) + "\n")
