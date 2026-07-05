Mini Transformer for Toy Translation.

Abstract. We train a compact Transformer on the WMT14 dataset. We use AdamW,
label smoothing and a cosine schedule. The main evaluation reports BLEU 28.4
and perplexity 4.2 on the validation split. Code is available at
https://github.com/example/mini-transformer.

A limitation is that all reported numbers use three random seeds. We evaluate
with the same tokenization and checkpoint averaging protocol as the baseline.
