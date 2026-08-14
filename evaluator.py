import requests
import json
import logging

# Ollama configuration
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:1.5b"

# Evaluation weights
WEIGHTS = {
    "correctness": 0.25,
    "factuality": 0.20,
    "relevance": 0.10,
    "completeness": 0.10,
    "reasoning": 0.10,
    "evidence": 0.10,
    "clarity": 0.05,
    "hallucination": 0.10,
}

logger = logging.getLogger(__name__)


def check_ollama():
    """Check if Ollama is running and the model is available."""
    try:
        response = requests.get(f"{OLLAMA_URL.rsplit('/', 1)[0]}/tags", timeout=2)
        if response.status_code == 200:
            tags = response.json().get("models", [])
            model_names = [model.get("name", "") for model in tags]
            is_available = any(MODEL_NAME in name for name in model_names)
            return True, is_available
        return False, False
    except requests.RequestException:
        return False, False


def build_evaluation_prompt(question, reference, model_a, model_b):
    """Build the evaluation prompt for the LLM."""
    prompt = f"""You are evaluating two AI-generated responses to a question.

Question: {question}

Reference Answer: {reference}

Model A Response: {model_a}

Model B Response: {model_b}

Compare each response against the reference answer. Prioritize factual accuracy over writing style. Identify incorrect claims, unsupported claims, and hallucinations. Do not prefer an answer simply because it is longer.

Evaluate both responses on these criteria (0-10 scale):
- Correctness: How accurate is the factual content?
- Factuality: Does it contain false or misleading statements?
- Relevance: Does it address the question?
- Completeness: Does it cover key points?
- Reasoning: Is the logic sound?
- Evidence: Is it supported by facts?
- Clarity: Is it easy to understand?
- Hallucination: Does it contain made-up information? (10=no hallucination, 0=severe hallucination)

Return ONLY valid JSON with no additional text:
{{
  "model_a": {{
    "correctness": <0-10>,
    "factuality": <0-10>,
    "relevance": <0-10>,
    "completeness": <0-10>,
    "reasoning": <0-10>,
    "evidence": <0-10>,
    "clarity": <0-10>,
    "hallucination": <0-10>
  }},
  "model_b": {{
    "correctness": <0-10>,
    "factuality": <0-10>,
    "relevance": <0-10>,
    "completeness": <0-10>,
    "reasoning": <0-10>,
    "evidence": <0-10>,
    "clarity": <0-10>,
    "hallucination": <0-10>
  }},
  "reason": "<brief explanation of which response is better and why>"
}}"""
    return prompt


def query_ollama(prompt):
    """Send a prompt to Ollama and get the response."""
    try:
        payload = {
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
        }
        response = requests.post(OLLAMA_URL, json=payload, timeout=60)
        response.raise_for_status()
        result = response.json()
        return result.get("response", "").strip()
    except requests.RequestException as e:
        logger.error(f"Ollama request failed: {e}")
        raise


def parse_scores(response_text):
    """Parse JSON scores from the LLM response."""
    try:
        # Try to extract JSON from the response
        start_idx = response_text.find("{")
        end_idx = response_text.rfind("}") + 1
        if start_idx == -1 or end_idx == 0:
            return None
        json_str = response_text[start_idx:end_idx]
        scores = json.loads(json_str)
        return scores
    except (json.JSONDecodeError, ValueError):
        return None


def validate_scores(scores):
    """Validate that scores are in the correct format."""
    if not scores:
        return False

    required_keys = {"model_a", "model_b", "reason"}
    if not required_keys.issubset(scores.keys()):
        return False

    criteria = ["correctness", "factuality", "relevance", "completeness", "reasoning", "evidence", "clarity", "hallucination"]

    for model_key in ["model_a", "model_b"]:
        if not isinstance(scores[model_key], dict):
            return False
        for criterion in criteria:
            if criterion not in scores[model_key]:
                return False
            try:
                score = int(scores[model_key][criterion])
                if not 0 <= score <= 10:
                    return False
            except (ValueError, TypeError):
                return False

    return True


def calculate_score(scores_dict):
    """Calculate weighted overall score for both models."""
    model_a_score = sum(
        scores_dict["model_a"].get(criterion, 0) * weight
        for criterion, weight in WEIGHTS.items()
    )
    model_b_score = sum(
        scores_dict["model_b"].get(criterion, 0) * weight
        for criterion, weight in WEIGHTS.items()
    )
    return round(model_a_score, 1), round(model_b_score, 1)


def get_winner(score_a, score_b, threshold=0.5):
    """Determine the winner based on scores."""
    diff = abs(score_a - score_b)
    if diff < threshold:
        return "Tie"
    return "Model A" if score_a > score_b else "Model B"


def evaluate_responses(question, reference, model_a, model_b):
    """Main evaluation function."""
    prompt = build_evaluation_prompt(question, reference, model_a, model_b)
    response = query_ollama(prompt)
    scores = parse_scores(response)

    if not validate_scores(scores):
        raise ValueError("Invalid response from model. Could not parse evaluation criteria.")

    score_a, score_b = calculate_score(scores)
    winner = get_winner(score_a, score_b)

    return {
        "scores": scores,
        "score_a": score_a,
        "score_b": score_b,
        "winner": winner,
    }
