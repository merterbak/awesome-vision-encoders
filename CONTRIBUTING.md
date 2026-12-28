# Contributing

## What belongs here

- Reusable image and video features, including global embeddings, patch grids and local descriptors.
- Papers that compare encoders, explain their behavior or improve the features they produce.
- Maintained libraries for training or running them.

For a full system, identify the reusable visual component and explain how to extract its features. Skip papers that only consume a frozen encoder, omit the visual encoder entirely or fine-tune one for a single narrow dataset. A controlled comparison of encoder choices belongs in Benchmarks and Analysis.

Check the latest paper version for withdrawals, corrections and evidence behind reported results. Leave out proposals whose only results are placeholders.

## Adding an entry

1. Check that it is not already listed.
2. Put it in the section that fits best, in ascending order of arXiv submission month or journal publication date.
3. Follow this format. Omit Code, Weights or Official if there is no link that meets the rules below.

   ```markdown
   #### Name (2026) · [Paper](https://arxiv.org/abs/0000.00000) · [Code](https://github.com/owner/repo) · [Weights](https://huggingface.co/owner/model) · [Official](https://owner.github.io/project)

   One sentence on what is different about it.

   <details>
   <summary>ℹ️ <i>More Information</i></summary>

   Explain what the model takes as input, what it outputs, and how its architecture or training differs from earlier work.

   Describe what the experiments establish. Name the relevant comparison and note any limitation that matters for reusing the encoder.

   </details>
   ```

4. Link to official implementations and checkpoints. Check that the repository contains code or links to an implementation. Omit announcements of future releases. Check the model card and files against the paper version.
   - Label the code link `Code (archived)` if the repository is archived.
   - Link to a checkpoint page or the exact section of an official download table. Verify that the file exists. Avoid temporary signed URLs and omit the weights link if the download is broken.
   - Label the weights link `Weights (gated)` if downloading requires accepting terms or requesting access.
   - For an adapter, replace the weights link with `[Adapter](https://huggingface.co/owner/adapter) · [Base model](https://huggingface.co/owner/base)`. Verify the base against the adapter configuration and link to a specific revision if required.
   - Use `Official` for the authors' project page or an announcement from their organization. Check that it covers this paper. Skip pages that only repeat the abstract.
5. Keep the visible description brief. Use the expandable summary to explain how the method works and give context for any reported result. Base both on the linked paper.
6. Run `python3 scripts/catalog.py` from the repository root. Include the refreshed `catalog.csv` and README paper count in the same pull request. To check for duplicates, ordering errors or a stale CSV without writing files, use `python3 scripts/catalog.py --check`. Both commands use the Python standard library.

If you are an author of the work, please say so in the pull request.

GitHub Actions runs both the catalog and SVG checks on pushes and pull requests. These checks run offline. Please verify external links and reported scores against the original sources.

## Fixing an entry

Broken links, wrong years and unclear descriptions are all worth a pull request. Include a source for factual changes.

## Updating the figures

The timeline uses the arXiv dates in the README. Edit `LANES` in `scripts/make_figures.py` to change the selection. Run `python3 scripts/make_figures.py` to redraw `assets/timeline.svg` and its phone version `assets/timeline-mobile.svg`, or add `--check` to verify them without writing files.

To regenerate the header, run the following from the repository root in a Python environment with the listed dependencies. The first run downloads [DINOv2-S/14](https://huggingface.co/facebook/dinov2-small). The bundled [cat photo by Stefan van der Walt](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea) is CC0.

```sh
python3 -m pip install "torch>=2.4" "transformers==4.53.3" pillow matplotlib numpy
python3 scripts/encoder.py
```
