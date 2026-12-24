import os

import pandas as pd

KB_PATH = os.path.join("data", "kb_articles.csv")

STRATEGIES = ["article", "window"]
WINDOW_WORDS = 20     # words per window chunk
WINDOW_STEP = 10      # a new window starts every 10 words, so neighbouring windows overlap by 10
WINDOW_TAIL = 10      # windows start at every multiple of 10 below len(words) - 10


# ================================================================ Task 1: chunk the knowledge base

def load_articles(path=KB_PATH):
   
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def window_starts(n_words, size=WINDOW_WORDS, step=WINDOW_STEP, tail=WINDOW_TAIL):
  
    return list(range(0, n_words - tail, step))


def build_chunks(strategy, articles=None):

    if articles is None:
        articles = load_articles()
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; use one of {STRATEGIES}")

    chunks = []
    for article_id, text in zip(articles["article_id"], articles["text"]):
        if strategy == "article":
            pieces = [text]
        else:
            words = text.split()
            pieces = [" ".join(words[start:start + WINDOW_WORDS]) for start in window_starts(len(words))]
        for piece in pieces:
            chunks.append({"chunk_id": len(chunks), "article_id": article_id, "text": piece})
    return chunks


# ================================================================ run

def main():
    articles = load_articles()

    # Task 1: chunk the knowledge base two ways
    for strategy in STRATEGIES:
        chunks = build_chunks(strategy, articles)
        per_article = pd.Series([c["article_id"] for c in chunks]).value_counts().sort_index()
        print(f"{strategy}: {len(chunks)} chunks "
              f"({per_article.min()} to {per_article.max()} per article)")
        first = chunks[0]
        print(f"  first chunk [{first['article_id']}]: {first['text']}")

    # Tasks 2-7 will be called from here.


if __name__ == "__main__":
    main()