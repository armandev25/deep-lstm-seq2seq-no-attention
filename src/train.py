import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from encoder import Encoder
from decoder import Decoder
from seq2seq import Seq2Seq
from tqdm import tqdm
import time
import random

# ================= DEVICE =================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= HYPERPARAMETERS =================
BATCH_SIZE = 16          # smaller for CPU
EMB_DIM = 256
HID_DIM = 256
NUM_LAYERS = 3           # fast-iteration mode
DROPOUT = 0.3
LR = 0.5
EPOCHS = 3
CLIP = 5.0
TEACHER_FORCING = 0.5

PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2

INPUT_DIM = 30000
OUTPUT_DIM = 30000

# ================= DATA LOADING =================

def load_file(path, limit=None):
    sequences = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            tokens = list(map(int, line.strip().split()))
            sequences.append(torch.tensor(tokens, dtype=torch.long))
    return sequences


def collate_fn(batch):
    return pad_sequence(batch, padding_value=PAD_IDX)


print("Loading training data...")
train_src = load_file("data/processed/train.src", limit=20000)
train_tgt = load_file("data/processed/train.tgt", limit=20000)

train_data = list(zip(train_src, train_tgt))

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=lambda batch: (
        collate_fn([x[0] for x in batch]),
        collate_fn([x[1] for x in batch]),
    ),
)

print(f"Loaded {len(train_data)} training pairs")

# ================= MODEL =================

encoder = Encoder(
    vocab_size=INPUT_DIM,
    emb_dim=EMB_DIM,
    hidden_dim=HID_DIM,
    num_layers=NUM_LAYERS,
    dropout=DROPOUT,
)

decoder = Decoder(
    vocab_size=OUTPUT_DIM,
    emb_dim=EMB_DIM,
    hidden_dim=HID_DIM,
    num_layers=NUM_LAYERS,
    dropout=DROPOUT,
)

model = Seq2Seq(encoder, decoder, DEVICE).to(DEVICE)

optimizer = optim.SGD(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

# ================= TRAINING =================

def train_epoch(model, loader, epoch_idx):
    model.train()
    epoch_loss = 0.0
    start_time = time.time()

    progress = tqdm(
        loader,
        desc=f"Epoch {epoch_idx}",
        leave=True,
        ncols=100,
    )

    for i, (src, trg) in enumerate(progress):
        src = src.to(DEVICE)
        trg = trg.to(DEVICE)

        optimizer.zero_grad()

        output = model(src, trg, TEACHER_FORCING)

        # Remove <SOS> token for loss
        output_dim = output.shape[-1]
        output = output[1:].reshape(-1, output_dim)
        trg = trg[1:].reshape(-1)

        loss = criterion(output, trg)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        optimizer.step()

        epoch_loss += loss.item()

        # Live stats every 50 batches
        if i > 0 and i % 50 == 0:
            elapsed = time.time() - start_time
            avg_batch = elapsed / (i + 1)
            remaining = avg_batch * (len(loader) - i - 1)

            progress.set_postfix({
                "loss": f"{epoch_loss/(i+1):.3f}",
                "avg_batch_s": f"{avg_batch:.2f}",
                "ETA_min": f"{remaining/60:.1f}",
            })

    return epoch_loss / len(loader)

# ================= MAIN LOOP =================

print("Starting training...\n")

for epoch in range(1, EPOCHS + 1):
    loss = train_epoch(model, train_loader, epoch)
    print(f"\nEpoch {epoch}/{EPOCHS} | Avg Loss: {loss:.4f}")

    torch.save(
        model.state_dict(),
        f"checkpoints/seq2seq_epoch_{epoch}.pt"
    )

print("\nTraining complete.")
