# EvalLite

A simple tool for evaluating and comparing AI-generated responses to the same question using a local LLM.

## About

EvalLite is a small experiment I built to understand how AI-generated responses can be evaluated instead of simply accepting the first answer produced by a model. The evaluator uses a small local model (Qwen 1.5B) running through Ollama to score responses on multiple criteria, then calculates a weighted score to determine the better response. I also wanted to explore LLM-as-a-Judge patterns in a lightweight way.

## Features

- Local LLM evaluation (no cloud API)
- Response comparison on 8 criteria
- Weighted scoring system (Python calculates the final score)
- Hallucination detection
- Human preference evaluation (human-in-the-loop)
- Sample questions for testing
- Simple Streamlit interface

## How It Works

1. You provide a question, reference answer, and two model responses
2. The local Qwen model evaluates both responses on:
   - Correctness (25%)
   - Factuality (20%)
   - Relevance (10%)
   - Completeness (10%)
   - Reasoning (10%)
   - Evidence (10%)
   - Clarity (5%)
   - Hallucination (10%)
3. Python calculates the weighted overall score
4. A winner is determined (or tie if scores are close)
5. You can then record your own preference

## Tech Used

- **Python** - Core logic
- **Streamlit** - Web interface
- **Ollama** - Local model runtime
- **Qwen 2.5 1.5B** - LLM evaluator
- **Pandas** - Data handling
- **Requests** - HTTP calls to Ollama

## Setup

### Prerequisites

1. Install Ollama from https://ollama.ai

2. Pull the Qwen model:
```bash
ollama pull qwen2.5:1.5b
```

3. Keep Ollama running in the background

### Installation

1. Clone this repo and navigate to the directory

2. Create a virtual environment:
```bash
python -m venv venv
```

3. Activate it:
```bash
# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

4. Install dependencies:
```bash
pip install -r requirements.txt
```

5. Run the app:
```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

## Example

**Question:** Who was the first person to reach the South Pole?

**Reference:** Roald Amundsen was the first person to reach the South Pole on December 14, 1911.

**Model A:** Roald Amundsen was the first person to reach the South Pole on December 14, 1911.

**Model B:** Robert Falcon Scott was the first person to reach the South Pole.

**Result:** Model A wins with 9.2/10 vs Model B 2.1/10. Model A is factually correct while Model B contains a major factual error.

## Limitations

- Small local models can make evaluation mistakes
- LLM-as-a-Judge is not a perfect approach
- Evaluation quality depends heavily on the reference answer
- The model may have biases in how it scores responses
- Human review is still valuable and sometimes necessary

## Future Ideas

- More comprehensive benchmark questions
- Support for other local models (Llama 2, Mistral)
- Track evaluation history
- Better agreement analysis between AI and human judgment

## Notes

This is a learning project. It demonstrates a simple evaluation pipeline but is not intended for production use. The Qwen 1.5B model is lightweight but has limitations compared to larger models.
