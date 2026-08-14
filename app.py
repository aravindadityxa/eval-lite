import streamlit as st
import pandas as pd
from evaluator import check_ollama, evaluate_responses

st.set_page_config(page_title="EvalLite", layout="wide")

# Check Ollama connection at startup
ollama_connected, model_available = check_ollama()


def display_status():
    """Display Ollama connection status."""
    col1, col2 = st.columns(2)
    with col1:
        if ollama_connected:
            st.success("[OK] Ollama: Connected")
        else:
            st.error("[FAIL] Ollama: Not connected")
    with col2:
        if model_available:
            st.success("[OK] Model: qwen2.5:1.5b loaded")
        else:
            st.warning("[WARN] Model: qwen2.5:1.5b not found")

    if not ollama_connected or not model_available:
        st.info(
            "To use EvalLite, start Ollama and ensure qwen2.5:1.5b is installed:\n"
            "`ollama pull qwen2.5:1.5b`"
        )


def load_sample_questions():
    """Load sample questions from CSV."""
    try:
        df = pd.read_csv("sample_questions.csv")
        return df
    except FileNotFoundError:
        return None


def display_results(result):
    """Display evaluation results."""
    st.subheader("Results")

    # Winner section
    winner = result["winner"]
    score_a = result["score_a"]
    score_b = result["score_b"]

    col1, col2, col3 = st.columns([1, 1, 1])
    with col1:
        if winner == "Model A":
            st.metric("Winner", "[WINNER] Model A", delta=f"+{score_a - score_b:.1f}")
        elif winner == "Model B":
            st.metric("Winner", "[WINNER] Model B", delta=f"+{score_b - score_a:.1f}")
        else:
            st.metric("Winner", "[TIE]", delta="~0.0")

    with col2:
        st.metric("Model A Score", f"{score_a}/10")

    with col3:
        st.metric("Model B Score", f"{score_b}/10")

    # Detailed scores table
    st.subheader("Detailed Scores")
    scores = result["scores"]

    table_data = {
        "Criterion": [
            "Correctness",
            "Factuality",
            "Relevance",
            "Completeness",
            "Reasoning",
            "Evidence",
            "Clarity",
            "Hallucination",
        ],
        "Model A": [
            scores["model_a"]["correctness"],
            scores["model_a"]["factuality"],
            scores["model_a"]["relevance"],
            scores["model_a"]["completeness"],
            scores["model_a"]["reasoning"],
            scores["model_a"]["evidence"],
            scores["model_a"]["clarity"],
            scores["model_a"]["hallucination"],
        ],
        "Model B": [
            scores["model_b"]["correctness"],
            scores["model_b"]["factuality"],
            scores["model_b"]["relevance"],
            scores["model_b"]["completeness"],
            scores["model_b"]["reasoning"],
            scores["model_b"]["evidence"],
            scores["model_b"]["clarity"],
            scores["model_b"]["hallucination"],
        ],
    }
    df_table = pd.DataFrame(table_data)
    st.table(df_table)

    # Reason
    st.subheader("Evaluation Reason")
    st.write(f"**{scores['reason']}**")


def display_human_evaluation():
    """Display human evaluation section."""
    st.subheader("Human Evaluation")
    st.write("Which response did you find better?")

    col1, col2 = st.columns(2)
    with col1:
        human_choice = st.radio(
            "Your preference:",
            ["Model A", "Model B", "Tie"],
            key="human_choice",
        )

    with col2:
        reason = st.text_area(
            "Why did you choose it?",
            placeholder="Share your thoughts...",
            key="human_reason",
        )

    return human_choice, reason


def main():
    st.title("EvalLite")
    st.markdown("Local LLM Response Evaluation")
    st.markdown("---")

    display_status()
    st.markdown("---")

    if not ollama_connected or not model_available:
        st.warning("Please set up Ollama before proceeding.")
        return

    # Sample questions loader
    sample_df = load_sample_questions()
    use_sample = st.checkbox("Load a sample question")

    col1, col2 = st.columns(2)
    with col1:
        question = st.text_area(
            "Question",
            placeholder="Enter the question here...",
            height=80,
            key="question",
        )

    with col2:
        if use_sample and sample_df is not None:
            selected_idx = st.selectbox(
                "Select a sample",
                range(len(sample_df)),
                format_func=lambda i: f"{sample_df.iloc[i]['category']}: {sample_df.iloc[i]['question'][:40]}...",
            )
            if selected_idx is not None:
                question = sample_df.iloc[selected_idx]["question"]

        reference = st.text_area(
            "Reference Answer",
            placeholder="Enter the reference/ground truth answer...",
            height=80,
            key="reference",
        )

    col1, col2 = st.columns(2)
    with col1:
        model_a = st.text_area(
            "Model A Response",
            placeholder="Paste the response from Model A...",
            height=120,
            key="model_a",
        )

    with col2:
        model_b = st.text_area(
            "Model B Response",
            placeholder="Paste the response from Model B...",
            height=120,
            key="model_b",
        )

    # Evaluation button
    if st.button("Evaluate Responses", type="primary"):
        if not all([question, reference, model_a, model_b]):
            st.error("Please fill in all fields before evaluating.")
        else:
            with st.spinner("Evaluating responses..."):
                try:
                    result = evaluate_responses(question, reference, model_a, model_b)
                    st.session_state.result = result
                except Exception as e:
                    st.error(f"Evaluation failed: {str(e)}")

    # Display results if available
    if "result" in st.session_state:
        result = st.session_state.result
        display_results(result)

        st.markdown("---")

        # Human evaluation section
        human_choice, human_reason = display_human_evaluation()

        # Summary
        ai_winner = result["winner"]
        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"**AI Judge:** {ai_winner}")
        with col2:
            st.write(f"**Human Preference:** {human_choice}")

        if human_choice != ai_winner:
            st.warning("[NOTE] AI and human evaluation differ.")


if __name__ == "__main__":
    main()
