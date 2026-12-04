import pandas as pd

LANGS = ["en", "sv", "ar"]

# input price in USD per 1M tokens, checked 2026-12-03 (openai.com/api/pricing)
# (model, tokenizer it is paired with, price)
MODELS = [
    ("gpt-3.5-turbo", "cl100k_base", 0.50),
    ("gpt-5.4-mini (assumed o200k)", "o200k_base", 0.75),
    ("gpt-5.4 (assumed o200k)", "o200k_base", 2.50),
]

df = pd.read_csv("token_counts.csv")

# average tokens per document, per tokenizer and language
avg = df.pivot_table(index="tokenizer", columns="lang",
                     values="tokens", aggfunc="mean")[LANGS]
print("Average tokens per document:")
print(avg.round(1))

rows = []
for model, tokenizer, price in MODELS:
    for lang in LANGS:
        tokens_per_doc = avg.loc[tokenizer, lang]
        cost_1000 = tokens_per_doc * 1000 * price / 1_000_000
        rows.append({"model": model, "lang": lang, "usd_per_1000_docs": cost_1000})

costs = pd.DataFrame(rows).pivot_table(index="model", columns="lang",
                                       values="usd_per_1000_docs")[LANGS]
print("\nInput cost in USD per 1 000 documents:")
print(costs.round(4))
print("\nSame, per 1 000 000 documents:")
print((costs * 1000).round(2))
costs.to_csv("costs.csv")


