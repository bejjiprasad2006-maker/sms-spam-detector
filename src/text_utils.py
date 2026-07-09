"""Small text-cleaning helpers for the SMS spam detector."""

import re
import string


def clean_text(text: str) -> str:
    """Return a simple normalized version of an SMS message."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " link ", text)
    text = re.sub(r"\d+", " number ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text
