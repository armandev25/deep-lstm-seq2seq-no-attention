# Sequence-to-Sequence Learning with Deep LSTMs (No Attention)

This repository implements and analyzes a classic encoder–decoder sequence-to-sequence model using deep LSTMs for machine translation.  
The implementation is inspired by early neural machine translation systems prior to attention mechanisms, particularly the work of Sutskever et al. (2014).

The project intentionally excludes attention to study the fixed-length context bottleneck and to empirically demonstrate the limitations that motivated later attention-based and Transformer architectures.

---

## Motivation

Transformers dominate modern NLP, but understanding why they work requires studying the limitations of earlier sequence-to-sequence models.

This project focuses on:
- Understanding fixed-length sentence representations
- Observing failure modes such as repetition and semantic drift
- Comparing decoding strategies under architectural constraints

Rather than optimizing for translation quality, the goal is conceptual clarity.

---

## Key Concepts Demonstrated

- Encoder–decoder architecture with deep LSTMs  
- Fixed-length sentence representation  
- Teacher forcing during training  
- Source sentence reversal (minimal time lag)  
- Gradient clipping for stable optimization  
- Greedy decoding vs beam search decoding  
- Architectural limitations without attention  

---

## Dataset

- IITB English–Hindi Parallel Corpus  
- Word-level tokenization  
- Fixed vocabulary with `<UNK>` handling  
- Source sentences reversed during training  

The dataset contains long, real-world sentences that highlight the weaknesses of fixed-length context representations.

---

## Model Architecture

- Encoder: 3-layer LSTM  
- Decoder: 3-layer LSTM  
- Embedding dimension: 256  
- Hidden dimension: 256  
- Context: single fixed-length vector (final encoder state)  
- Attention: not used (intentional)

This design mirrors early seq2seq neural machine translation models.

---

## Training Setup

- Epochs: 3  
- Vocabulary size: 30,000 (source and target)  
- Loss: cross-entropy  
- Optimizer: SGD  
- Gradient clipping enabled  
- Training performed on CPU  

Training converges stably with a consistent decrease in loss across epochs.

---

## Training Loss

![Training Loss](results/images/training_loss.png)

---

## Decoding Strategies

Two decoding methods are implemented and compared.

### Greedy Decoding
- Selects the highest-probability token at each step
- Fast but prone to repetition and local optima

### Beam Search (Beam Size = 3)
- Maintains multiple hypotheses during decoding
- Reduces early collapse and increases diversity
- Does not resolve architectural information loss

---

## Results and Observations

### Translation Behavior
- Short phrases are often reasonable
- Translation quality degrades significantly for long sentences
- Outputs show:
  - repetition of frequent function words
  - overuse of common postpositions
  - loss of semantic alignment

### Greedy vs Beam Search
Beam search improves decoding diversity compared to greedy decoding but does not eliminate repetition or semantic drift.

This indicates that the limitation is architectural rather than a decoding issue.

> As expected for a word-level seq2seq model without attention, translations exhibit repetition and overuse of frequent function words, especially for long sentences.  
> This illustrates the fixed-length context bottleneck described in early seq2seq literature.

---

## Why No Attention?

Attention is intentionally excluded in this project.

The objective is not to maximize BLEU score, but to:
- expose the limitations of fixed-length representations
- reproduce historically significant failure modes
- build intuition for why attention mechanisms and Transformers became necessary

---

## Artifacts

- Training loss curve  
- Sample translations (source, prediction, reference)  
- Greedy vs beam decoding comparison  

---

## Reference

Ilya Sutskever, Oriol Vinyals, Quoc V. Le.  
**Sequence to Sequence Learning with Neural Networks**, 2014.

---

## Future Work

- Attention-based seq2seq models  
- Transformer-based machine translation  
- Subword tokenization (BPE)  
- BLEU score evaluation  
- Larger-scale training  

---

## Takeaway

This project demonstrates that:
- Additional training improves fluency but does not solve repetition
- Beam search improves decoding but does not fix information loss
- The core limitation is architectural, not an implementation artifact

These observations provide strong intuition for modern attention-based models.
