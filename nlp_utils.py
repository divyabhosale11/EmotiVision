"""
nlp_utils.py  -  shared text preprocessing for EmotiVision.

The SAME function must be used for training and for prediction in the
Flask app, otherwise the model sees differently-cleaned text.

Pipeline: lowercase -> remove URLs/symbols/numbers -> expand negations
          -> tokenization -> stop word removal -> lemmatization
"""
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

for _pkg in ("stopwords", "wordnet", "omw-1.4"):
    nltk.download(_pkg, quiet=True)

# Negations / intensifiers change emotion ("not happy"), so we KEEP them
KEEP = {"not", "no", "nor", "never", "very", "too", "against", "but"}
STOP = set(stopwords.words("english")) - KEEP
LEM = WordNetLemmatizer()


def clean(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)          # URLs
    text = re.sub(r"\[name\]|\[religion\]", " ", text)      # GoEmotions masks
    text = text.replace("can't", "can not").replace("won't", "will not")
    text = re.sub(r"n't\b", " not", text)                    # don't -> do not
    text = re.sub(r"[^a-z\s]", " ", text)                    # punctuation, digits
    return re.sub(r"\s+", " ", text).strip()


def preprocess(text: str) -> list:
    """Return the list of cleaned tokens for one sentence."""
    tokens = clean(text).split()                             # tokenization
    tokens = [t for t in tokens if t not in STOP]            # stop word removal
    return [LEM.lemmatize(t) for t in tokens]                # lemmatization


if __name__ == "__main__":
    demo = "I can't believe he didn't call me back!!! Visit http://x.com, I was SO upset :("
    print("Before:", demo)
    print("After :", preprocess(demo))