# Bigram Language Model (Character-Level)

A simple character-level bigram language model implemented in PyTorch for learning the fundamentals of LLMs. This project follows along with the YouTube tutorial: [Let's build GPT: from scratch, in code, spelled out.](https://www.youtube.com/watch?v=kCc8FmEb1nY)

## Project Structure

- `input.txt`: Training text (Shakespeare content)
- `blm.py`: Contains the `BigramLanguageModel` class implementing a character-level bigram language model using `nn.Embedding`
- `main.py`: Training script that:
  - Loads and preprocesses text from `input.txt`
  - Creates character-to-integer and integer-to-character mappings
  - Splits data into training/validation sets (90/10 split)
  - Defines batching function for training
  - Initializes the model and runs text generation
- `.venv`: Python virtual environment with dependencies (PyTorch)

## How It Works

### Model Architecture
The model consists of a single embedding layer that maps input characters directly to logits for next character prediction:
- **Input**: Single character tokens (integers)
- **Embedding Layer**: Maps each character to a vector of size `vocab_size`
- **Forward Pass**: Returns logits and optionally computes cross-entropy loss
- **Generation**: Autoregressive sampling using softmax and multinomial sampling

### Data Flow
1. Raw text → Character encoding → Integer tensor
2. Batching: Creates `(x, y)` pairs where `y` is `x` shifted by one position (next character prediction)
3. Model: Embedding layer → Logits → Loss computation (if targets provided)
4. Generation: Iterative sampling from probability distribution

## Requirements

- PyTorch
- Python 3.x

Install dependencies with:
```bash
pip install torch
```

## Usage

1. Activate the virtual environment (if not already activated):
   - On Windows:
     ```powershell
     .\venv\Scripts\activate
     ```
   - On Unix/MacOS:
     ```bash
     source venv/bin/activate
     ```

2. Run the training and generation script:
   ```bash
   python main.py
   ```

The script will:
- Load and process the Shakespeare text from `input.txt`
- Train the bigram language model
- Generate sample text from the trained model

## Customization

### Hyperparameters (in `main.py`)
- `batch_size`: Number of sequences processed in parallel (default: 4)
- `context_length`: Length of input sequences (default: 8)

### Model Architecture
Modify the `BigramLanguageModel` class in `blm.py` to experiment with different architectures (e.g., adding more layers, changing embedding size).

### Data Source
Change the input file path in `main.py` to use different text files for training.

## Extension Ideas

1. Add a training loop with loss tracking and validation
2. Implement different context lengths or n-gram models (trigrams, etc.)
3. Add model saving/loading functionality
4. Experiment with different tokenization approaches (words vs characters)
5. Add temperature scaling for generation diversity control
6. Implement attention mechanisms to move beyond bigrams

## Learning Resources

- [Let's build GPT: from scratch, in code, spelled out.](https://www.youtube.com/watch?v=kCc8FmEb1nY) (YouTube tutorial)
- [The Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/)
- [Andrej Karpathy's nanoGPT](https://github.com/karpathy/nanoGPT)

## Acknowledgments

This project is inspired by and follows the code from the YouTube tutorial by Andrej Karpathy on building a GPT-like language model from scratch.