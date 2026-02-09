import torch
import math
from encoder import Encoder
from decoder import Decoder
from seq2seq import Seq2Seq

# =========================================================
# DEVICE
# =========================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================================================
# CONFIG
# =========================================================
EMB_DIM = 256
HID_DIM = 256
NUM_LAYERS = 3
DROPOUT = 0.3

INPUT_DIM = 30000
OUTPUT_DIM = 30000

PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2

CHECKPOINT = "checkpoints/seq2seq_epoch_3.pt"

# Choose decoding strategy: "greedy" or "beam"
DECODING_STRATEGY = "beam"
BEAM_SIZE = 3

# =========================================================
# LOAD VOCABULARIES
# =========================================================
def load_vocab(path):
    idx2word = {}
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            idx2word[i] = line.strip()
    return idx2word

src_idx2word = load_vocab("data/processed/src_vocab.txt")
tgt_idx2word = load_vocab("data/processed/tgt_vocab.txt")

# =========================================================
# LOAD MODEL
# =========================================================
encoder = Encoder(INPUT_DIM, EMB_DIM, HID_DIM, NUM_LAYERS, DROPOUT)
decoder = Decoder(OUTPUT_DIM, EMB_DIM, HID_DIM, NUM_LAYERS, DROPOUT)

model = Seq2Seq(encoder, decoder, DEVICE).to(DEVICE)
model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
model.eval()

# =========================================================
# GREEDY DECODING
# =========================================================
def greedy_decode(src_tensor, max_len=40):
    src_tensor = src_tensor.to(DEVICE)

    with torch.no_grad():
        hidden, cell = model.encoder(src_tensor)

    input_token = torch.tensor([SOS_IDX], device=DEVICE)
    outputs = []

    for _ in range(max_len):
        with torch.no_grad():
            output, hidden, cell = model.decoder(input_token, hidden, cell)

        next_token = output.argmax(1).item()

        if next_token == EOS_IDX:
            break

        outputs.append(next_token)
        input_token = torch.tensor([next_token], device=DEVICE)

    return outputs

# =========================================================
# BEAM SEARCH DECODING
# =========================================================
def beam_decode(src_tensor, beam_size=3, max_len=40):
    src_tensor = src_tensor.to(DEVICE)

    with torch.no_grad():
        hidden, cell = model.encoder(src_tensor)

    beams = [([SOS_IDX], 0.0, hidden, cell)]
    completed = []

    for _ in range(max_len):
        new_beams = []

        for tokens, score, h, c in beams:
            last_token = tokens[-1]

            if last_token == EOS_IDX:
                completed.append((tokens, score))
                continue

            input_token = torch.tensor([last_token], device=DEVICE)

            with torch.no_grad():
                output, h_new, c_new = model.decoder(input_token, h, c)

            log_probs = torch.log_softmax(output, dim=1)
            topk_probs, topk_ids = torch.topk(log_probs, beam_size)

            for i in range(beam_size):
                token = topk_ids[0][i].item()
                token_score = topk_probs[0][i].item()

                new_beams.append(
                    (tokens + [token], score + token_score, h_new, c_new)
                )

        beams = sorted(new_beams, key=lambda x: x[1], reverse=True)[:beam_size]

    completed.extend([(tokens, score) for tokens, score, _, _ in beams])
    best_tokens = max(completed, key=lambda x: x[1])[0]

    return best_tokens[1:]  # remove <SOS>

# =========================================================
# LOAD TEST DATA
# =========================================================
def load_test_pairs(src_path, tgt_path, limit=10):
    pairs = []
    with open(src_path, encoding="utf-8") as fs, open(tgt_path, encoding="utf-8") as ft:
        for i, (s, t) in enumerate(zip(fs, ft)):
            if i >= limit:
                break
            src = torch.tensor(list(map(int, s.split()))).unsqueeze(1)
            tgt = list(map(int, t.split()))
            pairs.append((src, tgt))
    return pairs

test_pairs = load_test_pairs(
    "data/processed/test.src",
    "data/processed/test.tgt",
    limit=10
)

# =========================================================
# WRITE TRANSLATIONS
# =========================================================
with open("results/sample_translations.txt", "w", encoding="utf-8") as out:
    for i, (src, tgt) in enumerate(test_pairs):

        if DECODING_STRATEGY == "beam":
            pred_ids = beam_decode(src, BEAM_SIZE)
        else:
            pred_ids = greedy_decode(src)

        src_words = [src_idx2word[int(x)] for x in src.squeeze(1)]
        tgt_words = [tgt_idx2word[int(x)] for x in tgt]
        pred_words = [tgt_idx2word[int(x)] for x in pred_ids]

        out.write(f"SENTENCE {i+1}\n")
        out.write("SOURCE:\n")
        out.write(" ".join(src_words) + "\n\n")

        out.write(f"PREDICTION ({DECODING_STRATEGY.upper()}):\n")
        out.write(" ".join(pred_words) + "\n\n")

        out.write("REFERENCE:\n")
        out.write(" ".join(tgt_words) + "\n\n")
        out.write("-" * 60 + "\n\n")

print("Decoding complete. Results saved to results/sample_translations.txt")
