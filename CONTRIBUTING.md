# Contributing

Found a broken link or a mistake? Send a pull request. Include a source for factual corrections.

## Adding a paper

This list covers reusable vision encoders, encoder comparisons, feature extraction methods and libraries.

1. Check the [README](README.md) for duplicates. Copy a nearby entry and sort by first arXiv submission or journal publication date.
2. Summarize the paper in one sentence. Under `Details`, explain how the method works, how to extract features and what the experiments show.
3. Check for corrections or withdrawals. Verify every link. Include official code and matching weights when available. Use `Official` for project pages or announcements that go beyond the abstract.

Use `Code (archived)` or `Weights (gated)` when needed. For adapters, link the `Adapter` and the exact `Base model` from its configuration.

Run `python3 scripts/catalog.py` from the repository root. Submit the updated README and `catalog.csv` together. If you're an author, say so in the pull request.

<details>
<summary>Updating the figures</summary>

For the timeline, edit `LANES` in `scripts/make_figures.py` and run `python3 scripts/make_figures.py`.

The header uses [DINOv2-S/14](https://huggingface.co/facebook/dinov2-small) and [Stefan van der Walt’s cat photo](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea) (CC0).

```sh
python3 -m pip install "torch>=2.4" "transformers==4.53.3" pillow matplotlib numpy
python3 scripts/encoder.py
```

</details>
