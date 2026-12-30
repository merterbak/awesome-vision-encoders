# Contributing

Found a broken link or a mistake? Send a pull request. Include a source for factual corrections.

## Adding a paper

This list covers reusable vision encoders, encoder comparisons, feature extraction methods and libraries.

1. Check the [README](README.md) for duplicates. Follow the format of a nearby entry. Sort by the month in the arXiv ID or the journal publication date.
2. Summarize the paper in one sentence. Under `Details`, explain how the method works, how to extract features and what the experiments show.
3. Check for corrections or withdrawals. Verify every link. Include official code and matching weights when available. Use `Official` for project pages or announcements that go beyond the abstract.

Use `Code (archived)` or `Weights (gated)` when needed. For adapters, link the `Adapter` and the exact `Base model` from its configuration.

Run `python3 scripts/catalog.py` from the repository root. Submit the updated README and `catalog.csv` together. If you're an author, say so in the pull request.

### Vision encoders for vision-language models

Give a paper its own entry in [this section](README.md#encoders-built-for-vision-language-models) only when it passes all three tests.

1. **Original method.** Identify the new operation or training objective that changes how a model learns, selects, combines or compresses visual features.
2. **Direct evidence.** Describe an experiment in which the authors removed or replaced the proposed method. Explain what they kept fixed and how the change affected accuracy, latency or compute. Include any losses alongside the gains.
3. **Reuse.** Explain how another model could use the method, including which features to extract and where to find them.

Model rankings, swaps between unrelated backbones and sweeps over resolution, parameter count or token budget alone do not qualify. If a later release applies a method already covered, link it under the original paper's Details. Give it a separate entry only for a distinct contribution with its own controlled comparison.

#### Hugging Face comparison

List one representative checkpoint per model family, in alphabetical order by family. Prefer a release from the authors with a public vision configuration. The table compares vision transformers with a single patch size and width. These checkpoints do not count as papers.

Add another checkpoint from the same family only when the vision backbone, patch embedding, positional encoding or attention pattern changes. Name the difference in the vision encoder column. A change in scale, input resolution, training data or language model alone does not qualify. Keep one row if the only difference is which layers feed the projector or how it maps their outputs.

Link the checkpoint and its vision configuration. If the checkpoint names an external backbone, link that backbone's configuration. Verify the spatial patch size, number of vision blocks and hidden width before projection. Mark gated weights.

<details>
<summary>Updating the figures</summary>

For the timeline, edit `LANES` in `scripts/make_figures.py` and run `python3 scripts/make_figures.py`.

The header uses [DINOv2-S/14](https://huggingface.co/facebook/dinov2-small) and [Stefan van der Walt’s cat photo](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea) (CC0).

```sh
python3 -m pip install "torch>=2.4" "transformers==4.53.3" pillow matplotlib numpy
python3 scripts/encoder.py
```

</details>
