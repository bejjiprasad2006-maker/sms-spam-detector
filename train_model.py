"""Train and compare ML models for SMS spam detection.

Run:
    python train_model.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.text_utils import clean_text


DATA_PATH = Path("data") / "SMSSpamCollection"
CUSTOM_EXAMPLES_PATH = Path("data") / "custom_examples.csv"
MODEL_DIR = Path("models")
BEST_MODEL_PATH = MODEL_DIR / "spam_detector_pipeline.joblib"
REPORT_PATH = MODEL_DIR / "model_report.txt"
TOP_FEATURES_PATH = MODEL_DIR / "top_features.txt"


def load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Dataset not found. Run `python download_dataset.py` first."
        )

    df = pd.read_csv(DATA_PATH, sep="\t", names=["label", "message"])

    if CUSTOM_EXAMPLES_PATH.exists():
        custom_df = pd.read_csv(CUSTOM_EXAMPLES_PATH)
        df = pd.concat([df, custom_df], ignore_index=True)

    df["clean_message"] = df["message"].apply(clean_text)
    return df


def build_models() -> dict[str, Pipeline]:
    return {
        "Naive Bayes": Pipeline(
            [
                ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2))),
                ("model", MultinomialNB()),
            ]
        ),
        "Logistic Regression": Pipeline(
            [
                ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2))),
                ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        ),
        "Linear SVM": Pipeline(
            [
                ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2))),
                (
                    "model",
                    CalibratedClassifierCV(
                        LinearSVC(class_weight="balanced"),
                    ),
                ),
            ]
        ),
    }


def get_feature_direction(pipeline: Pipeline) -> np.ndarray:
    """Return one score per TF-IDF feature; positive means more spam-like."""
    model = pipeline.named_steps["model"]

    if isinstance(model, MultinomialNB):
        classes = list(model.classes_)
        spam_index = classes.index("spam")
        ham_index = classes.index("ham")
        return model.feature_log_prob_[spam_index] - model.feature_log_prob_[ham_index]

    if isinstance(model, LogisticRegression):
        coef = model.coef_[0]
        return coef if list(model.classes_)[1] == "spam" else -coef

    if isinstance(model, CalibratedClassifierCV):
        coefficient_sets = [
            calibrated.estimator.coef_[0]
            for calibrated in model.calibrated_classifiers_
        ]
        return np.mean(coefficient_sets, axis=0)

    raise TypeError(f"Feature explanation is not implemented for {type(model).__name__}.")


def format_top_features(pipeline: Pipeline, model_name: str, top_n: int = 15) -> str:
    vectorizer = pipeline.named_steps["tfidf"]
    feature_names = vectorizer.get_feature_names_out()
    feature_direction = get_feature_direction(pipeline)

    spam_indices = np.argsort(feature_direction)[-top_n:][::-1]
    ham_indices = np.argsort(feature_direction)[:top_n]

    lines = [f"Model: {model_name}", "=" * (len(model_name) + 7), ""]
    lines.append("Top spam-associated words/phrases:")
    for index in spam_indices:
        lines.append(f"{feature_names[index]:<24} {feature_direction[index]:.4f}")

    lines.extend(["", "Top ham-associated words/phrases:"])
    for index in ham_indices:
        lines.append(f"{feature_names[index]:<24} {feature_direction[index]:.4f}")

    return "\n".join(lines)


def main() -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    df = load_dataset()

    x = df["clean_message"]
    y = df["label"]

    models = build_models()
    results = []
    best_name = ""
    best_model = None
    best_f1 = -1.0

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    spam_f1_scorer = make_scorer(f1_score, pos_label="spam")

    report_lines = [
        "SMS Spam Detection Model Report",
        "=" * 36,
        "",
        "Evaluation method: 5-fold stratified cross-validation",
        "Metric: spam F1-score",
        "",
    ]
    feature_report_sections = []

    for name, pipeline in models.items():
        scores = cross_val_score(pipeline, x, y, cv=cv, scoring=spam_f1_scorer)
        mean_f1 = float(scores.mean())
        std_f1 = float(scores.std())

        results.append({"model": name, "spam_f1_mean": mean_f1, "spam_f1_std": std_f1})

        report_lines.extend(
            [
                f"Model: {name}",
                f"Spam F1-score: {mean_f1:.4f} +/- {std_f1:.4f}",
                "-" * 36,
                "",
            ]
        )

        pipeline.fit(x, y)
        feature_report_sections.append(format_top_features(pipeline, name))

        if mean_f1 > best_f1:
            best_f1 = mean_f1
            best_name = name
            best_model = pipeline

    if best_model is None:
        raise RuntimeError("No model was trained.")

    joblib.dump(best_model, BEST_MODEL_PATH)

    results_df = pd.DataFrame(results).sort_values("spam_f1_mean", ascending=False)
    report_lines.insert(3, f"Best model: {best_name}")
    report_lines.insert(4, f"Best spam F1-score: {best_f1:.4f}")
    report_lines.insert(5, "")
    report_lines.extend(["Model comparison:", results_df.to_string(index=False)])
    REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")
    TOP_FEATURES_PATH.write_text("\n\n".join(feature_report_sections), encoding="utf-8")

    print(results_df.to_string(index=False))
    print(f"\nBest model: {best_name}")
    print(f"Saved trained pipeline to {BEST_MODEL_PATH}")
    print(f"Saved report to {REPORT_PATH}")
    print(f"Saved top features to {TOP_FEATURES_PATH}")


if __name__ == "__main__":
    main()
