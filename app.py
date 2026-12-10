#!/usr/bin/env python3
"""
ISOM5160 Homework 3 - Web-attack detector (Streamlit Community Cloud app)

Loads my fine-tuned CodeBERT model from the Hugging Face Hub and labels
request or log-like text (an HTTP request line, query string, URL path or
log entry) as a likely web attack ("payload") or benign, with a confidence
percentage. A second section re-checks 20 of my own validation rows, which
the model never saw during training.

Deployment settings (Streamlit Community Cloud):
    - Python 3.12 (Advanced settings).
    - The model repo is public; if an HF_TOKEN is needed, it goes in the
      app's Streamlit secrets only, never in this file or the repository.

GenAI acknowledgment: this app was drafted with Claude (Anthropic, via
Claude Code) at my request. I reviewed it, tested it and am responsible for it.

Teaching prototype only - not a production security control.
"""

from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
from transformers import pipeline

PATCH_VERSION = "Patch v1"
STUDENT_ID = "21326926"
MODEL_ID = "Alandesuu/web-attack-codebert"  # my fine-tuned model on the Hugging Face Hub

MAX_INPUT_CHARS = 20_000  # longer pastes are cut to their last 20,000 characters
SHORT_TEXT_CHARS = 70     # text width in the results table
SAMPLE_FILE = Path(__file__).resolve().parent / "validation_samples.csv"

# What each model label means for a non-technical reader.
LABEL_INFO = {
    "payload": {
        "title": "Likely web attack (payload)",
        "advice": "Treat this request as suspicious: block it or pass it to the security team.",
        "is_alert": True,
    },
    "benign": {
        "title": "Looks benign",
        "advice": "No attack pattern found. This is not a guarantee that the request is safe.",
        "is_alert": False,
    },
}

# Example inputs for the drop-down (request lines and query strings).
EXAMPLES = {
    "SQL injection in a query string": "GET /products.php?id=1' OR '1'='1' -- HTTP/1.1",
    "Cross-site scripting in a search box": "GET /search?q=<script>alert(document.cookie)</script> HTTP/1.1",
    "Path traversal to a system file": "GET /download?file=../../../../etc/passwd HTTP/1.1",
    "Normal product page request": "GET /shop/products?category=shoes&size=42&page=2 HTTP/1.1",
    "Normal add-to-cart form data": "item_id=1043&quantity=2&colour=blue",
}

# Known limitation seen in testing, shown under the input box.
FORMAT_NOTE = ("Works best on query strings, URL paths and request records like the training data. "
               "The training data has almost no short request lines and no web-server access-log "
               "lines, so the model often flags normal ones such as 'GET /index.html HTTP/1.1' "
               "as attacks.")


@st.cache_resource
def print_patch_banner():
    """Print the patch number to the command window once per server start.

    Returns:
        str: the patch number that was printed.
    """
    print(f"ISOM5160 HW3 web-attack detector - {PATCH_VERSION} (model: {MODEL_ID})", flush=True)
    return PATCH_VERSION


def get_hf_token():
    """Read the Hugging Face token from Streamlit secrets, if one is set.

    Returns:
        str | None: the token, or None when no secrets are configured.
    """
    try:
        return st.secrets.get("HF_TOKEN")
    except (StreamlitSecretNotFoundError, FileNotFoundError):
        return None


@st.cache_resource(show_spinner="Loading the fine-tuned model (first visit takes about a minute)...")
def load_classifier(model_id, token):
    """Load the fine-tuned text-classification pipeline once and reuse it.

    Args:
        model_id: Hugging Face Hub id of the fine-tuned model.
        token: Hugging Face token or None (the model repo is public).

    Returns:
        transformers.Pipeline: the classifier, running on CPU.
    """
    return pipeline(
        "text-classification",
        model=model_id,
        token=token,
        device="cpu",
        model_kwargs={"low_cpu_mem_usage": False},
    )


def prepare_input(raw_text):
    """Clean the pasted text and cap its length.

    Args:
        raw_text: text from the input box.

    Returns:
        tuple[str, bool]: (cleaned text, True if it was shortened).
        The cleaned text is "" when the input is empty or only spaces.
    """
    text = raw_text.strip()
    if len(text) > MAX_INPUT_CHARS:
        # Keep the end: in request-style text the URL or body comes last.
        return text[-MAX_INPUT_CHARS:], True
    return text, False


def count_tokens(classifier, text):
    """Count the tokens the tokenizer makes from a text before truncation.

    Args:
        classifier: the loaded pipeline.
        text: cleaned input text.

    Returns:
        int: number of tokens, including the start and end tokens.
    """
    return len(classifier.tokenizer(text, verbose=False)["input_ids"])


def classify_texts(classifier, texts):
    """Label one or more texts.

    Args:
        classifier: the loaded pipeline.
        texts: list of cleaned input texts.

    Returns:
        list[dict]: one {"label": "payload" | "benign", "score": float 0-1} per text.
    """
    # truncation=True keeps the last tokens (the tokenizer truncates from the left).
    results = classifier(texts, truncation=True, batch_size=8)
    return [{"label": r["label"], "score": float(r["score"])} for r in results]


def shorten(text, width=SHORT_TEXT_CHARS):
    """Return a one-line preview of a text for tables.

    Args:
        text: any text.
        width: maximum characters to keep.

    Returns:
        str: the text on one line, cut with "..." when longer than width.
    """
    one_line = " ".join(text.split())
    return one_line if len(one_line) <= width else one_line[:width] + "..."


@st.cache_data
def load_validation_samples(path):
    """Read my saved validation rows (never used for training).

    Args:
        path: Path of validation_samples.csv (columns Idx, label_name, Sentence).

    Returns:
        list[dict]: one {"idx", "label", "text"} per row.
    """
    table = pd.read_csv(path, dtype={"Sentence": str}, keep_default_na=False)
    return [
        {"idx": int(row.Idx), "label": row.label_name, "text": row.Sentence}
        for row in table.itertuples(index=False)
    ]


def score_samples(samples, predictions):
    """Compare predictions with the true labels of the validation rows.

    Args:
        samples: rows from load_validation_samples().
        predictions: output of classify_texts() for the same rows, in order.

    Returns:
        tuple[list[dict], dict]: table rows for display, and a summary with
        keys n, correct, accuracy, false_positive, false_negative.
    """
    rows = []
    for number, (sample, pred) in enumerate(zip(samples, predictions), start=1):
        rows.append({
            "#": number,
            "Dataset Idx": sample["idx"],
            "Text (short)": shorten(sample["text"]),
            "True label": sample["label"],
            "Prediction": pred["label"],
            "Confidence": f"{pred['score']:.1%}",
            "Match": "✅" if pred["label"] == sample["label"] else "❌",
        })
    n = len(rows)
    correct = sum(row["Match"] == "✅" for row in rows)
    summary = {
        "n": n,
        "correct": correct,
        "accuracy": correct / n if n else 0.0,
        "false_positive": sum(r["Prediction"] == "payload" and r["True label"] == "benign" for r in rows),
        "false_negative": sum(r["Prediction"] == "benign" and r["True label"] == "payload" for r in rows),
    }
    return rows, summary


def show_prediction(prediction, n_tokens, max_tokens, was_shortened):
    """Show one result as a label, a confidence percentage and advice.

    Args:
        prediction: {"label", "score"} from classify_texts().
        n_tokens: token count of the input.
        max_tokens: how many tokens the model reads.
        was_shortened: True if the input was cut to MAX_INPUT_CHARS.
    """
    info = LABEL_INFO.get(prediction["label"])
    if info is None:  # an unexpected label name: show it rather than crash
        st.warning(f"Unexpected label from the model: {prediction['label']} ({prediction['score']:.1%})")
        return
    message = f"**{info['title']}** - confidence **{prediction['score']:.1%}**\n\n{info['advice']}"
    if info["is_alert"]:
        st.error(message)
    else:
        st.success(message)
    if was_shortened:
        st.info(f"The text was longer than {MAX_INPUT_CHARS:,} characters, so only its last "
                f"{MAX_INPUT_CHARS:,} characters were checked.")
    if n_tokens > max_tokens:
        st.info(f"The text is {n_tokens:,} tokens long; the model read the last {max_tokens} tokens, "
                "where the URL and request body usually are.")


def show_single_check(classifier):
    """Render the 'check one request' section: example picker, input box and result.

    Args:
        classifier: the loaded pipeline.
    """
    st.subheader("Check a request or log line")
    choice = st.selectbox("Start from an example, or type your own", ["(type your own)", *EXAMPLES])
    default_text = EXAMPLES.get(choice, "")
    raw_text = st.text_area("Request or log-like text", value=default_text, height=140,
                            placeholder="e.g. GET /search?q=shoes HTTP/1.1")
    st.caption(FORMAT_NOTE)
    if st.button("Classify", type="primary"):
        text, was_shortened = prepare_input(raw_text)
        if not text:
            st.warning("Please paste a request, URL or log line first.")
            return
        try:
            prediction = classify_texts(classifier, [text])[0]
            n_tokens = count_tokens(classifier, text)
        except (RuntimeError, ValueError) as error:
            st.error(f"The model could not process this text: {error}")
            return
        show_prediction(prediction, n_tokens, classifier.tokenizer.model_max_length, was_shortened)


def show_sample_test(classifier):
    """Render the 'check my validation rows' section: accuracy, error counts and table.

    Args:
        classifier: the loaded pipeline.
    """
    st.subheader("Check 20 of my validation rows")
    st.write("These rows come from my validation split, which was held out from training. "
             "The true label is the dataset's own label.")
    if not st.button("Run the 20-row check"):
        return
    try:
        samples = load_validation_samples(SAMPLE_FILE)
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Could not read {SAMPLE_FILE.name}: {error}")
        return
    with st.spinner(f"Classifying {len(samples)} rows..."):
        texts = [prepare_input(sample["text"])[0] for sample in samples]
        predictions = classify_texts(classifier, texts)
    rows, summary = score_samples(samples, predictions)
    st.metric(f"Accuracy on {summary['n']} validation rows", f"{summary['accuracy']:.1%}")
    st.write(f"Correct: {summary['correct']} / {summary['n']} | "
             f"False positives (benign flagged as attack): {summary['false_positive']} | "
             f"False negatives (attack missed): {summary['false_negative']}")
    st.dataframe(pd.DataFrame(rows), hide_index=True)


def main():
    """Build the page: identity, prototype note, single check and sample check."""
    st.set_page_config(page_title="ISOM5160 HW3 - Web-attack detector", layout="wide")
    print_patch_banner()

    st.title("Web-attack detector")
    st.write(f"**Student ID:** {STUDENT_ID}  |  ISOM5160 Homework 3  |  {PATCH_VERSION}")
    st.warning("Teaching prototype only - not a production security control. "
               "Do not use it to block real traffic.")
    st.caption(f"Model: fine-tuned CodeBERT, [{MODEL_ID}](https://huggingface.co/{MODEL_ID})")

    try:
        classifier = load_classifier(MODEL_ID, get_hf_token())
    except (OSError, ValueError, RuntimeError) as error:
        st.error(f"The model could not be loaded from the Hugging Face Hub: {error}")
        st.stop()

    show_single_check(classifier)
    st.divider()
    show_sample_test(classifier)


if __name__ == "__main__":
    main()
