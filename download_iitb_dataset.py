from datasets import load_dataset

dataset = load_dataset("cfilt/iitb-english-hindi")

def write_parallel(split, max_samples=None):
    src_file = open(f"en_{split}.txt", "w", encoding="utf-8")
    tgt_file = open(f"hi_{split}.txt", "w", encoding="utf-8")

    data = dataset[split]
    if max_samples:
        data = data.shuffle(seed=42).select(range(max_samples))

    for pair in data["translation"]:
        en = pair["en"].strip()
        hi = pair["hi"].strip()

        if en and hi:
            src_file.write(en + "\n")
            tgt_file.write(hi + "\n")

    src_file.close()
    tgt_file.close()

write_parallel("train", max_samples=200_000)
write_parallel("validation")
write_parallel("test")
