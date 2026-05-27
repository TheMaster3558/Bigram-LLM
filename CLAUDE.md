# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

### Running the Model
To train and generate text from the bigram language model:
```bash
python main.py
```

### Requirements
This project requires PyTorch. Install dependencies with:
```bash
pip install torch
```

### Virtual Environment
A virtual environment is already configured in `.venv`. To activate it:
```bash
# On Windows:
.\venv\Scripts\activate
# On Unix/MacOS:
source venv/bin/activate
```

## Architecture Overview

### Core Components
1. **blm.py**: Contains the `BigramLanguageModel` class which implements a simple character-level bigram language model using PyTorch nn.Embedding
2. **main.py**: Training script that:
   - Loads and preprocesses text from `input.txt`
   - Creates character-to-integer and integer-to-character mappings
   - Splits data into training/validation sets (90/10 split)
   - Defines batching function for training
   - Initializes the model and runs text generation

### Model Details
- **Input**: Single character tokens
- **Architecture**: Single embedding layer that maps input characters directly to logits for next character prediction
- **Forward pass**: Returns logits and optionally computes cross-entropy loss
- **Generation**: Autoregressive sampling using softmax and multinomial sampling

### Data Flow
1. Raw text → Character encoding → Integer tensor
2. Batching: Creates (x, y) pairs where y is x shifted by one position
3. Model: Embedding layer → Logits → Loss computation (if targets provided)
4. Generation: Iterative sampling from probability distribution

## Development Notes

### File Structure
- `input.txt`: Training text (Shakespeare content)
- `blm.py`: Model implementation
- `main.py`: Training and generation script
- `.venv`: Python virtual environment with dependencies

### Customization Points
- **Hyperparameters** in main.py:
  - `batch_size`: Number of sequences processed in parallel (default: 4)
  - `context_length`: Length of input sequences (default: 8)
- **Model architecture**: Modify `BigramLanguageModel` in blm.py for different architectures
- **Data source**: Change the input file path in main.py to use different text

### Extension Ideas
1. Add training loop with loss tracking and validation
2. Implement different context lengths or n-gram models
3. Add model saving/loading functionality
4. Experiment with different tokenization approaches (words vs characters)
5. Add temperature scaling for generation diversity control