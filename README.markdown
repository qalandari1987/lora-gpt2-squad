# LoRA Fine-Tuning Experiments on GPT-2 with SQuAD Dataset

This project implements **LoRA (Low-Rank Adaptation)** fine-tuning experiments on the GPT-2 model using the SQuAD dataset for question-answering tasks. It leverages PyTorch, Hugging Face's `transformers`, `peft`, and `trl` libraries to fine-tune GPT-2 with various LoRA configurations, evaluate performance using SQuAD metrics (Exact Match and F1), and analyze failure cases. The code is modular, reproducible, and optimized for both local and cloud environments (e.g., Google Colab).

## Table of Contents
- [Features](#features)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Training](#training)
- [Inference](#inference)
- [Evaluation and Visualization](#evaluation-and-visualization)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgments](#acknowledgments)

## Features
- Modular codebase with separate modules for dataset, models, and utilities.
- Fine-tunes GPT-2 with LoRA using multiple configurations (ranks, learning rates, target modules).
- Processes the SQuAD dataset for question-answering tasks.
- Evaluates models with various decoding strategies (greedy, top-k, nucleus, temperature).
- Visualizes training/evaluation loss curves and parameter count vs. performance.
- Analyzes failure cases with detailed reporting.
- Supports resuming training from checkpoints and GPU/CPU execution.
- Saves models, metrics, and visualizations for reproducibility.

## Dataset
The project uses the **SQuAD v1.1 dataset**, which includes:
- **Context-question-answer triplets** for training and validation.
- **Train split**: ~87,000 examples (subset of 2,000 used for efficiency).
- **Validation split**: ~10,000 examples (subset of 50 used for evaluation).

**Download**: The dataset is automatically downloaded via the `datasets` library or can be pre-downloaded and placed in `./data/squad_dataset`.

**Source**: [SQuAD Dataset](https://rajpurkar.github.io/SQuAD-explorer/)

## Project Structure
```
lora-gpt2-squad/
├── data/                     # Dataset and model checkpoints
│   └── squad_dataset/        # SQuAD dataset (auto-downloaded or pre-placed)
├── src/                      # Source code
│   ├── main.py               # Main script for training, inference, and evaluation
│   ├── dataset.py            # Dataset loading and preprocessing
│   ├── models.py             # Model and LoRA configuration
│   └── utils.py              # Utility functions for experiments
├── results/                  # Experiment results (metrics, plots, failure cases)
├── requirements.txt          # Python dependencies
├── LICENSE                   # MIT License
└── README.md                 # Project documentation
```

## Requirements
- Python 3.8+
- PyTorch 1.9+ with CUDA (optional for GPU)
- Hugging Face `transformers`, `datasets`, `peft`, `trl`, `evaluate`
- Access to SQuAD dataset (auto-downloaded)
- Optional: Google Colab for cloud execution

See `requirements.txt` for a complete list.

## Installation
1. **Clone the Repository**:
   ```bash
   git clone https://github.com/<your-username>/lora-gpt2-squad.git
   cd lora-gpt2-squad
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Download NLTK Resources** (for tokenization in some cases):
   ```bash
   python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
   ```

4. **Prepare Dataset** (optional):
   - The dataset is automatically downloaded by `main.py`.
   - Alternatively, pre-download SQuAD and place it in `./data/squad_dataset`.

## Usage
1. **Prepare the Environment**:
   Ensure dependencies are installed and the dataset is accessible.

2. **Run Training and Evaluation**:
   ```bash
   python src/main.py --data_dir ./data/squad_dataset --output_dir ./data/lora_experiments --results_dir ./results
   ```

3. **Run Inference**:
   To generate answers for a specific question-context pair:
   ```bash
   python src/main.py --infer --model_path ./data/lora_experiments/r8_lr0.0001_modules_c_attn/checkpoint --context "Your context here" --question "Your question here"
   ```

## Training
The script runs experiments with:
- **LoRA Configurations**: Ranks (8, 32), learning rates (1e-4, 5e-4), target modules (`c_attn`, `c_attn+c_fc`).
- **Batch Size**: 4 (train/eval).
- **Epochs**: 5 (configurable).
- **Optimizer**: Adam.
- **Loss**: CrossEntropyLoss with label masking for prompts.
- **Checkpointing**: Saves best model and last 2 checkpoints.

Metrics (Exact Match, F1) are computed and saved per experiment.

## Inference
Inference uses multiple decoding strategies:
- Greedy, Top-K (10, 25, 50), Nucleus (0.8, 0.9, 0.95), Temperature (0.7, 1.0, 1.3).
- Outputs are saved as tables and JSON files in `results/`.

Example output:
```
Question: What is the capital of France?
Prediction: France
Ground Truth: France
```

## Evaluation and Visualization
- **Metrics**: Exact Match and F1 scores for each decoding strategy.
- **Visualizations**: Loss curves and parameter count vs. F1 score plots.
- **Failure Analysis**: Saves up to 5 failure cases per experiment in JSON format.

Results are saved in `./results/<experiment_name>/`.

## Contributing
Contributions are welcome! To contribute:
1. Fork the repository.
2. Create a feature branch (`git checkout -b feature/your-feature`).
3. Commit changes (`git commit -m "Add your feature"`).
4. Push to the branch (`git push origin feature/your-feature`).
5. Open a Pull Request.

Please follow PEP 8 and include tests where applicable.

## License
This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## Acknowledgments
- [SQuAD Dataset](https://rajpurkar.github.io/SQuAD-explorer/)
- [Hugging Face](https://huggingface.co/) for `transformers`, `datasets`, `peft`, `trl`
- [PyTorch](https://pytorch.org/) for the deep learning framework
- Inspired by LoRA research (Hu et al., 2021)