import pandas as pd 
import tiktoken 
from transformers import AutoTokenizer

LANGS = ["en", "sv", "ar" ]

def load_docs(lang):
    """ Read data/<lang>.txt and return a list of documents."""

    with open (f"data/{lang}.txt", encoding="utf-8") as f:
        text = f.read()

        return [d.strip() for d in text.split("\n---\n") if d.strip()]

def make_counters():
    """Return a dict: tokenizer name -> function (text) -> number of tokens."""

    cl100k = tiktoken.get_encoding("cl100k_base")
    o200k = tiktoken.get_encoding("o200k_base")
    xlmr = AutoTokenizer.from_pretrained("xlm-roberta-base")

    return {
        "cl100k_base": lambda text: len(cl100k.encode(text)),
        "o200k_base": lambda text: len(o200k.encode(text)),                                  
        "xlm-roberta-base": lambda text: len(xlmr.encode(text, add_special_tokens=False)),
    }

if __name__ == "__main__":
    counters = make_counters()
    rows = []

    for lang in LANGS:
        docs = load_docs(lang)
        for i, doc in enumerate(docs):
            for name, count in counters.items():
                rows.append({
                    "doc": i + 1,
                    "lang": lang,
                    "tokenizer": name,
                    "tokens": count(doc),
                    "chars": len(doc),
                })

    df = pd.DataFrame(rows)
    df.to_csv("token_counts.csv", index=False)

    totals = df.pivot_table(index="tokenizer", columns="lang",
                            values="tokens", aggfunc="sum")[LANGS]
    print("Total tokens (all 6 documents):")
    print(totals)
    


