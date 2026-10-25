# 🤖 Mini GPT Generators

## 📌 Project Overview

The **Mini GPT Generators** repository contains two small-scale **GPT-style transformer language models**, written from scratch in **PyTorch**, designed to explore the fundamentals of **Natural Language Processing (NLP)** and **Deep Learning**.

Both models are **decoder-only transformers** trained at the **character level**, without any pre-built transformer modules:
- An **Automatic Code Generator**, trained on Python instruction–code pairs
- A **Poem Generator**, trained on a poetry corpus

The purpose of these projects is to demonstrate how language models can:
- Learn patterns from text datasets
- Predict the next character from the preceding context
- Generate text from a prompt or theme
- Reproduce the core mechanics of GPT-style text generation

The core model follows Andrej Karpathy's tutorial [*Let's build GPT: from scratch, in code, spelled out*](https://www.youtube.com/watch?v=kCc8FmEb1nY), first trained on the Tiny Shakespeare corpus, then extended in this repository to two new datasets with temperature and top-k sampling.

---

# 🎯 Repository Objectives

* Understand the fundamentals of language modeling
* Implement the transformer architecture from "Attention Is All You Need" by hand
* Train small-scale transformers on new text datasets
* Generate text automatically from prompts
* Experiment with creative AI generation
* Improve generated output quality through sampling strategies and preprocessing

---

# 🧠 Repository Structure

This repository contains two separate AI generation projects.

---

## 1. Automatic Code Generator

This project trains a GPT-style model to continue Python programming instructions with code.

### 🔹 Main Features

* Dataset preparation from Hugging Face (`iamtarun/python_code_instructions_18k_alpaca`)
* Structured training format: `### Instruction:` followed by `### Code:`
* Character-level tokenization (693-character vocabulary)
* Training on ~11.1M characters of instruction–code pairs
* Prompt-based code continuation

---

### 🔹 Learning Goals

This project demonstrates:
- How language models learn the syntax and structure of code
- Sequential text prediction
- Model training, validation and checkpointing
- Inference from a trained model

---

## 2. Poem / Creative Text Generator

This project trains a GPT-style model to generate poems from a title or theme given by the user.

### 🔹 Main Features

* Dataset preparation from Hugging Face (`merve/poetry`)
* Structured poem format: `=== POEM ===`, title, author, poem body, `=== END ===`
* Character-level tokenization (83-character vocabulary)
* Training on ~620K characters of poetry
* Theme-based generation from a user-supplied title
* **Temperature scaling** and **top-k sampling** for more stable, poem-like output

---

### 🔹 Learning Goals

This project demonstrates:
- Creative AI text generation
- How a model learns poetic form (line breaks, rhythm, vocabulary)
- Controlling output randomness with temperature and top-k
- The limits of small character-level models

---

# 🏗️ Model Architecture

Each component is implemented by hand (see `poem-generator/model.py`):

| Component | Implementation |
|-----------|----------------|
| Token Embedding | Converts each character ID into a dense vector |
| Position Embedding | Learned positional embeddings for each position in the context |
| Self-Attention Head | Key, query and value projections; scaled dot-product attention (÷ √d) with a causal mask |
| Multi-Head Attention | Parallel heads, concatenated, followed by an output projection and dropout |
| Feed-Forward Network | Linear → ReLU → Linear (4× expansion), with dropout |
| Transformer Block | Pre-LayerNorm with residual connections around attention and feed-forward |
| Language Modeling Head | Final LayerNorm, then a projection onto the vocabulary logits |
| Generation | Autoregressive sampling over a sliding 256-character context |

---

# 📊 Models & Datasets

| | Poem Generator | Code Generator |
|-----------|----------------|----------------|
| Dataset | `merve/poetry` | `python_code_instructions_18k_alpaca` |
| Training text | ~620K characters | ~11.1M characters |
| Vocabulary | 83 characters | 693 characters |
| Parameters | ~0.85M | ~1.0M |
| Sampling | Temperature + top-k | Multinomial sampling |

---

# ⚙️ Training Setup

| Hyperparameter | Value |
|-----------|------------|
| Layers / Heads / Embedding size | 4 / 4 / 128 |
| Context length | 256 characters |
| Batch size | 16 |
| Optimizer | AdamW (learning rate 3e-4) |
| Dropout | 0.2 |
| Training iterations | 10,000 |
| Train / Validation split | 90% / 10% |
| Loss | Cross-entropy |
| Checkpointing | Best model saved by validation loss, plus the final model |

---

# 🛠️ Technologies Used

| Component | Technology |
|-----------|------------|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Datasets | Hugging Face `datasets` |
| Model | Decoder-only transformer (GPT-style) |
| Tokenization | Character-level |

---

# 📂 Repository Structure

```text
mini-gpt-generators/
│
├── automatic-code-generator/
│   ├── prepare_dataset.py      # downloads the dataset and writes data.txt
│   ├── train.py                # model definition and training
│   ├── generate.py             # loads the model and generates code
│   └── data.txt                # prepared training text
│
├── poem-generator/
│   ├── prepare_dataset_poem.py # downloads the poetry dataset and writes data.txt
│   ├── model.py                # PoemGPT model definition
│   ├── train_poem.py           # training script
│   ├── generate_poem.py        # generates a poem from a title
│   └── data.txt                # prepared training text
│
├── requirements.txt
└── README.md
```

---

# ▶️ Setup & Installation

## 1. Clone the repository

```bash
git clone https://github.com/hussein-bachir/mini-gpt-generators.git
cd mini-gpt-generators
```

---

## 2. Create virtual environment

```bash
python -m venv .venv
```

Activate environment:

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

---

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Running the Projects

## 🔹 Poem Generator

```bash
cd poem-generator
python prepare_dataset_poem.py
python train_poem.py
python generate_poem.py
```

## 🔹 Code Generator

```bash
cd automatic-code-generator
python prepare_dataset.py
python train.py
python generate.py
```

A CUDA GPU is used automatically if available; otherwise training runs on CPU (slower).

---

# 🧪 Example Output

Poem generator, with the title **"The Moon Forgot My Name"**:

```text
The from traint the setter ward,
Betrain as paintion with bing bood:
He she green the pray passe morned well
The spries bade sight heaven sice,
And myse thou everning world a gace,
...
The shadow, migles and work the stars arms of my cast
That do quent of the sead.
```

The model clearly learned the **form** of poetry: short lines, punctuation, line breaks and poetic vocabulary (*heaven, love, beauty, sea, shadow, stars*). It did not learn **meaning**: many words are invented and the poem is only loosely related to the title, which is expected from a character-level model of under 1M parameters.

| Criterion | Rating |
|-----------|--------|
| Poetic structure | 6 / 10 |
| Grammar | 2 / 10 |
| Meaning | 2 / 10 |
| Theme relevance | 2 / 10 |
| Creativity | 4 / 10 |

---

# 🚨 Challenges & Considerations

* Character-level generation produces misspelled and invented words
* Small models (under 1M parameters) have limited contextual understanding
* Many poems in the dataset use archaic English, so the output imitates old-fashioned language
* Training on CPU is slow without a CUDA GPU

---

# 📚 Key Learning Outcomes

These projects demonstrate:
- Implementing self-attention, multi-head attention and transformer blocks from scratch
- Autoregressive language modeling with cross-entropy loss
- Dataset preparation and structured training formats
- Validation-based checkpointing
- Controlling generation with temperature and top-k sampling
- Critically evaluating generated output

---

# 💡 Future Improvements

* Replace character-level encoding with subword tokenization (e.g. Byte Pair Encoding)
* Scale the model with more layers, heads and a larger embedding size
* Train longer and compare outputs across checkpoints
* Tune temperature and top-k systematically
* Create a graphical user interface
* Deploy as a web application

---

# 🙏 Credits

* Model architecture and training loop based on Andrej Karpathy's *Let's build GPT* tutorial
* Vaswani et al. (2017), *Attention Is All You Need*
* The poem generator was developed with **Chaza Hafez Mokdad** as a project for the Deep Learning course (IN446) at the Lebanese University

---

# 🏁 Conclusion

The Mini GPT Generators repository provides hands-on experience with the building blocks of modern language models, implemented from scratch rather than imported from a library.

Both models learn the structure of their domain, Python code or poetry, from raw characters alone. Their limitations point directly to the techniques used in modern GPT systems: subword tokenization, larger models and more training data.
