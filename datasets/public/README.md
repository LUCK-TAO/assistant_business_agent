# Public evaluation samples

`t2_retrieval_sample.json` is a reproducible learning sample derived from the public
`mteb/T2Retrieval` dataset on Hugging Face.

The current generator selects 120 queries, retains every relevance label found
in the source window, pads the candidate corpus to at least 500 documents, and
uses a fixed seed to create equally sized development and held-out test splits.

It is intended for learning and retrieval-pipeline validation. The upstream
dataset is published under the Apache-2.0 license; retain attribution and review
the upstream dataset card before redistribution.

Regenerate the sample with:

```powershell
python -m scripts.download_t2_sample
```
