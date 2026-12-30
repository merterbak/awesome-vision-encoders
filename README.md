# Awesome Vision Encoders [![Awesome](https://awesome.re/badge.svg)](https://awesome.re)

A curated list of vision encoders, from CLIP and SigLIP to DINOv3 and V-JEPA 2 with papers, code and weights. These models turn images and video into vectors for search, segmentation, robotics and vision language models.

[292 papers in CSV](catalog.csv) · [Contribute](#contributing)

<picture>
  <source media="(max-width: 680px)" srcset="assets/encoder-mobile.png">
  <img src="assets/encoder.png" alt="DINOv2-S/14 encodes a cat photo into one 384-value image vector for search and 1,176 patch vectors for matching regions. Both eyes light up on the patch similarity map.">
</picture>

Example: a cat photo encoded with DINOv2-S/14. [Photo credit](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea)

## Contents

- [Timeline](#timeline)
- [Language-Supervised Encoders](#language-supervised-encoders)
- [Self-Supervised Encoders](#self-supervised-encoders) · [Contrastive and self-distillation](#contrastive-and-self-distillation) · [Masked and predictive](#masked-and-predictive)
- [Multi-Teacher Encoders](#multi-teacher-encoders)
- [Backbone Architectures](#backbone-architectures) · [Efficient and on-device](#efficient-and-on-device)
- [Spatial and Video Encoders](#spatial-and-video-encoders) · [Segmentation, geometry and humans](#segmentation-geometry-and-humans) · [Video](#video-encoders) · [Feature upsampling](#feature-upsampling)
- [Retrieval and Matching](#retrieval-and-matching) · [Instance and place retrieval](#instance-and-place-retrieval) · [Local features](#local-features) · [Multimodal retrieval](#multimodal-retrieval)
- [Encoders Built for Vision-Language Models](#encoders-built-for-vision-language-models)
- [Domain-Specific Encoders](#domain-specific-encoders) · [Robotics](#robotics) · [Medicine](#medicine) · [Biology](#biology) · [Earth observation](#earth-observation) · [Documents](#documents)
- [Benchmarks and Analysis](#benchmarks-and-analysis)
- [Libraries](#libraries)
- [Related Lists](#related-lists)

## Timeline

<picture>
  <source media="(max-width: 680px)" srcset="assets/timeline-mobile.svg">
  <img src="assets/timeline.svg" alt="Selected encoders from 2019 to 2026 grouped by language supervision, self-supervision, distillation, geometry, video and retrieval.">
</picture>

Each section is in chronological order. Repositories marked **archived** no longer accept changes. Weights marked **gated** require accepting terms or requesting access. **Official** links to a project page or announcement from the team behind the paper.

## Language-Supervised Encoders

Encoders trained on image-text pairs. Contrastive models can be queried with text. Some captioning models cannot, because they come without a text encoder.

#### ALIGN (2021) · [Paper](https://arxiv.org/abs/2102.05918) · [Official](https://research.google/blog/align-scaling-up-visual-and-vision-language-representation-learning-with-noisy-text-supervision/)

A dual encoder trained on over 1B noisy pairs of images and alt text. Shows that scale can make up for the noise.

<details>
<summary>Details</summary>

ALIGN trains separate image and text towers on minimally filtered alt text. Despite the noise, it transfers to ImageNet and supports retrieval with text queries or queries that combine images and text.

The image tower is an EfficientNet and the language tower is a BERT encoder. Training pulls paired images and captions together in a normalized embedding space and uses other examples in the batch as negatives. The corpus is built with simple frequency and text filters, so many pairs are loosely related. The authors test the joint space on Flickr30K and COCO retrieval and evaluate the visual tower separately on ImageNet and VTAB. Those two evaluations distinguish language alignment from the quality of the vision features.

</details>

#### CLIP (2021) · [Paper](https://arxiv.org/abs/2103.00020) · [Code](https://github.com/openai/CLIP) · [Weights](https://huggingface.co/openai/clip-vit-large-patch14) · [Official](https://openai.com/index/clip/)

Trains image and text encoders together on 400M web pairs. Can classify images zero-shot from text prompts.

<details>
<summary>Details</summary>

CLIP learns to identify matching captions within a batch. The paper compares ResNet and ViT image encoders, each paired with a Transformer text encoder. Both produce vectors in a shared space, where a symmetric contrastive loss gives matching images and captions higher scores.

To classify an image, CLIP turns class names into prompts and ranks them by similarity to the image vector. Its largest model matched the original supervised ResNet-50 on ImageNet without training on ImageNet examples. The paper also found that results depend on prompt wording and that transfer is weaker on some specialized datasets.

</details>

#### DeCLIP (2021) · [Paper](https://arxiv.org/abs/2110.05208) · [Code](https://github.com/Sense-GVT/DeCLIP) · [Weights](https://github.com/Sense-GVT/DeCLIP#declip-model-zoo)

Adds self-supervision and nearest-neighbor supervision to train CLIP on less data.

<details>
<summary>Details</summary>

DeCLIP adds supervision within each modality, augmented image-text views, and similar pairs retrieved from a neighbor bank. Its ResNet-50 reported 60.4% zero-shot ImageNet accuracy using about one seventh of CLIP's training data.

The additional losses create supervision from several views of the same example. An image can be matched to both versions of its caption, and a nearby caption from a different pair can provide a further positive. The paper compares these signals with the standard image–text objective and tests both ResNet and ViT backbones. Its claim about data efficiency concerns the number of training pairs used in the reported comparison. Model size, augmentation, and the amount of training compute are separate factors.

</details>

#### FILIP (2021) · [Paper](https://arxiv.org/abs/2111.07783)

Matches image patches to text tokens instead of comparing two global vectors.

<details>
<summary>Details</summary>

FILIP scores each visual or textual token against its closest token in the other modality. Both encoders can still run independently before retrieval, and the resulting matches can localize words to regions.

The late-interaction score is computed from a similarity matrix between image patches and text tokens. For each token, FILIP picks its best match in the other sequence, then combines the scores for contrastive training. This keeps token information available where a single pooled vector would hide small objects or attributes. FILIP300M supplies the training pairs. The paper tests transfer with classification and retrieval and visualizes patch-to-word matches, while the retrieval calculation still has to compare multiple vectors per item.

</details>

#### LiT (2021) · [Paper](https://arxiv.org/abs/2111.07991) · [Code](https://github.com/google-research/vision_transformer/blob/main/vit_jax/models_lit.py) · [Weights](https://github.com/google-research/vision_transformer#lit-models) · [Official](https://research.google/blog/locked-image-tuning-adding-language-understanding-to-image-models/)

Keeps a pretrained image encoder frozen and trains only the text encoder.

<details>
<summary>Details</summary>

LiT tests which tower to freeze and finds that training the text tower against a fixed pretrained image tower works best. The approach applies to CNN, ViT, and MLP-Mixer backbones.

The recipe separates visual pretraining from language alignment. A pretrained image encoder supplies fixed features, and contrastive tuning teaches a text model to place captions near the corresponding images. The authors compare locked and trainable tower combinations and find their strongest setting with the vision tower locked. They also test image backbones pretrained with different supervision, which makes LiT useful as a way to add classification and retrieval through prompts to the features of an existing model.

</details>

#### BASIC (2021) · [Paper](https://arxiv.org/abs/2111.10050)

Scales data, model size and batch size together for contrastive training.

<details>
<summary>Details</summary>

BASIC combines 6.6 billion noisy image-text pairs, models up to 3 billion parameters, and batches of 65,536. The paper reports 85.7% zero-shot ImageNet top-1 and examines robustness under natural distribution shifts.

The paper scales the image–text corpus, the model, and the number of negatives available in each contrastive step. Gradient checkpointing and model parallelism make the largest runs feasible. An image tower built with a ViT and a text tower produce embeddings that are compared with class prompts at inference. Alongside ImageNet, the authors report results on natural shifts such as ImageNet-R, ImageNet-Sketch, and ObjectNet. These results measure the combined recipe, so they should be read together with the paper's ablations when attributing gains.

</details>

#### Florence (2021) · [Paper](https://arxiv.org/abs/2111.11432) · [Official](https://www.microsoft.com/en-us/research/publication/florence-a-new-foundation-model-for-computer-vision/)

Pretrains a hierarchical vision backbone on paired images and text, then adapts it for retrieval, object detection and video recognition.

<details>
<summary>Details</summary>

Florence trains a CoSwin image tower and a text tower with a contrastive objective that can treat images sharing the same text label as positives. The pooled image vector goes into the shared retrieval space. Spatial features from the backbone feed the object detection heads.

The paper adapts the backbone to video with a temporal extension and compares zero-shot transfer with fine-tuning for each task. It reports 83.74% zero-shot top-1 on ImageNet and 62.4 box mAP after fine-tuning on COCO.

</details>

#### SLIP (2021) · [Paper](https://arxiv.org/abs/2112.12750) · [Code (archived)](https://github.com/facebookresearch/SLIP) · [Weights](https://github.com/facebookresearch/SLIP#results-and-pre-trained-models)

Combines CLIP training with a self-supervised image loss.

<details>
<summary>Details</summary>

SLIP trains one ViT with a contrastive objective on images alone alongside image-text matching. In experiments on YFCC15M, the combined objective improved zero-shot classification and linear probing over baselines trained with each objective separately.

The language branch uses matching captions to supervise an image embedding, while the branch trained on images alone pulls together two augmented views of the same photo. Both losses update the same visual backbone. The strongest evidence comes from comparing zero-shot classification, linear probing, and fine-tuning under matched training conditions. The gains are most clear for zero-shot and frozen linear classification in the reported experiments. This makes SLIP a useful comparison when deciding whether to add supervision from images to a contrastive recipe.

</details>

#### BLIP (2022) · [Paper](https://arxiv.org/abs/2201.12086) · [Code (archived)](https://github.com/salesforce/BLIP) · [Weights](https://huggingface.co/Salesforce/blip-itm-base-coco) · [Official](https://www.salesforce.com/blog/blip-bootstrapping-language-image-pretraining/)

Generates captions for web images, filters out the noisy ones and trains one model for retrieval and captioning.

<details>
<summary>Details</summary>

BLIP uses a captioner and filter to enrich noisy web supervision, then trains image-text contrastive, matching, and objectives for language modeling. The resulting model transfers to retrieval, captioning, and question answering.

BLIP's multimodal mixture of encoder–decoder modes shares parameters across understanding and generation. The text tower can encode a caption independently, cross-attend to a visual representation to score a match, or decode text conditioned on the image. Its captioner and filter, called CapFilt, improve the web corpus used for training by adding generated descriptions and screening poor pairs. The resulting checkpoints are evaluated on COCO and Flickr retrieval, image captioning, and VQA, with a separate test for zero-shot transfer to video-language tasks.

</details>

#### CoCa (2022) · [Paper](https://arxiv.org/abs/2205.01917) · [Official](https://research.google/blog/image-text-pre-training-with-contrastive-captioners/)

An image-text encoder-decoder trained with contrastive and captioning losses together.

<details>
<summary>Details</summary>

CoCa's early decoder layers produce an embedding of the text alone for contrastive learning. Later layers attend to image features for autoregressive captioning, letting one architecture handle retrieval and generation.

CoCa splits the decoder so its lower layers can form an independent text vector and its upper layers can condition on the image. The contrastive head can therefore index images and captions separately for retrieval, while the captioning head decodes a description from visual features. Both objectives reuse the same forward computation. The authors also convert class labels from labeled images into text and mix those examples with web alt-text. They test recognition, retrieval, VQA, and captioning under different adaptation settings.

</details>

#### BEiT-3 (2022) · [Paper](https://arxiv.org/abs/2208.10442) · [Code](https://github.com/microsoft/unilm/tree/master/beit3) · [Weights](https://github.com/microsoft/unilm/tree/master/beit3#download-checkpoints) · [Official](https://www.microsoft.com/en-us/research/blog/2022-a-look-back-at-a-year-of-accelerating-progress-in-ai/#advancing-ai-foundations-and-accelerating-progress)

Shares attention across image patches and words while giving each modality its own feedforward layers.

<details>
<summary>Details</summary>

BEiT-3 learns to predict missing tokens in images, text and paired examples. Shared attention layers connect patches within a photograph and relate them to words in a caption. For classification, the released code passes an image through the encoder without any text, drops the first token and averages the remaining vectors. Keeping them separate preserves the patch grid.

For semantic segmentation, the authors connect the vision branch to a dense prediction adapter and Mask2Former. With inference at multiple scales, this system reached 62.8 mIoU on ADE20K, compared with 61.4 for FD-SwinV2-G. The experiment used a larger backbone than either of the public Base and Large checkpoints.

</details>

#### FLIP (2022) · [Paper](https://arxiv.org/abs/2212.00794) · [Code (archived)](https://github.com/facebookresearch/flip) · [Weights](https://github.com/facebookresearch/flip#results-and-pre-trained-flip-models)

Speeds up CLIP training by removing a large share of the image patches.

<details>
<summary>Details</summary>

FLIP drops random image patches during CLIP training, freeing compute for larger batches or more training examples. Full images can be used at inference, and the paper compares scaling at fixed training data.

At training time, FLIP samples a subset of the image patches before running the vision Transformer. This spends less compute on each image and lets the same budget cover more images or a larger model. The text tower and contrastive objective stay largely familiar. The authors compare masking ratios and ways of adapting the encoder back to full images. The work is primarily an efficiency study, with downstream gains tied to how the saved compute is reinvested.

</details>

#### OpenCLIP (2022) · [Paper](https://arxiv.org/abs/2212.07143) · [Code](https://github.com/mlfoundations/open_clip) · [Weights](https://huggingface.co/laion/CLIP-ViT-bigG-14-laion2B-39B-b160k) · [Official](https://laion.ai/blog/giant-openclip/)

Reproducible scaling laws for CLIP, measured on public LAION data.

<details>
<summary>Details</summary>

OpenCLIP measures power-law trends across public LAION training runs for retrieval, zero-shot classification, and fine-tuning. Differences from OpenAI CLIP under similar recipes show that the training distribution affects the scaling curve.

The experiments vary model size, examples seen, and training data using the OpenCLIP codebase to separate their effects. Evaluation includes retrieval, frozen linear probing, and end-to-end adaptation as well as classification with prompts. The authors compare recipes trained on LAION and OpenAI's WIT distribution and find that gains do not extrapolate identically across datasets. For checkpoint selection, the study is a reminder that data distribution and downstream task can matter as much as the number of parameters.

</details>

#### SigLIP (2023) · [Paper](https://arxiv.org/abs/2303.15343) · [Code](https://github.com/google-research/big_vision/blob/main/big_vision/trainers/proj/image_text/siglip.py) · [Weights](https://huggingface.co/google/siglip-so400m-patch14-384)

Replaces CLIP's softmax loss with a pairwise sigmoid loss that also works well at small batch sizes.

<details>
<summary>Details</summary>

SigLIP scores individual matched and mismatched pairs with a binary sigmoid loss. This avoids global softmax normalization, and the batch-size study finds that the marginal benefit falls quickly past tens of thousands of examples.

Each image–text pair is treated as a binary decision using a learned scale and bias. Positive and negative pairs can be scored in chunks, reducing the need to synchronize a globally normalized similarity matrix across devices. The paper studies the ratio of negative to positive pairs as well as the number of distinct examples. It also combines the loss with a locked image encoder in SigLiT. The batch-size results are empirical properties of these training settings and do not imply a universal optimum.

</details>

#### EVA-CLIP (2023) · [Paper](https://arxiv.org/abs/2303.15389) · [Code](https://github.com/baaivision/EVA/tree/master/EVA-CLIP) · [Weights](https://huggingface.co/QuanSun/EVA-CLIP)

Better initialization, optimization and augmentation for training large CLIP models.

<details>
<summary>Details</summary>

EVA-CLIP combines pretrained EVA vision initialization with changes to optimization and augmentation. EVA-02-CLIP-L/14+, with 430 million parameters, reports 80.4% zero-shot ImageNet top-1 after six billion seen samples.

EVA-CLIP starts with an image tower that has already learned from visual targets aligned with language. Its training recipe also changes the optimizer and the way images are augmented to get more from a given number of examples seen. The report compares model families at several scales using zero-shot classification across multiple datasets. EVA-02-CLIP-L/14+ offers a useful operating point when a model with several billion parameters is too costly, although the comparison depends on the training distribution and benchmark mix.

</details>

#### CLIPA (2023) · [Paper](https://arxiv.org/abs/2305.07017) · [Code](https://github.com/UCSC-VLAA/CLIPA) · [Weights](https://github.com/UCSC-VLAA/CLIPA/tree/master/clipa_torch#model-weights)

Finds that the larger the encoder, the shorter the image and text sequences it can be trained on.

<details>
<summary>Details</summary>

CLIPA studies how aggressively image and text tokens can be shortened as encoders grow. Image resizing and syntax-aware text masking gave the best overall scaling among the reduction strategies tested.

The authors shorten sequences during most of pretraining and evaluate how well representations survive different choices of crop, resize, and removing text tokens. The best strategies retain semantics in the visible image or caption while avoiding the cost of full sequences. A later adaptation stage brings the model back to longer inputs. The reported efficiency gains depend on the model scale, hardware, and baseline schedule. The main finding is how the amount of input a model can tolerate changes with encoder capacity.

</details>

#### CapPa (2023) · [Paper](https://arxiv.org/abs/2306.07915) · [Code](https://github.com/google-research/big_vision/blob/main/big_vision/models/proj/cappa/cappa.py)

Pretrains by captioning alone and performs on par with contrastive training.

<details>
<summary>Details</summary>

CapPa compares caption prediction with contrastive pretraining at matched data, compute, and model capacity. The encoder trained on captions remains competitive on classification and transfers especially well to captioning and visual question answering.

A standard encoder–decoder Transformer provides the comparison point, with image captions as training targets. CapPa mixes autoregressive caption generation with a setting that predicts caption tokens in parallel, encouraging the decoder to use visual evidence. The paper compares closely matched runs and probes the visual encoder on downstream tasks independently of caption quality. Because the encoder trained on captions is designed around image-conditioned generation, the resulting features are especially relevant to systems that will attach their own text decoder.

</details>

#### CLIPA-v2 (2023) · [Paper](https://arxiv.org/abs/2306.15658) · [Code](https://github.com/UCSC-VLAA/CLIPA) · [Weights](https://huggingface.co/UCSC-VLAA/ViT-H-14-CLIPA-336-datacomp1B)

Extends training with shorter sequences to fine-tuning and scales the recipe to ViT-H/14.

<details>
<summary>Details</summary>

CLIPA-v2 retains shortened sequences during the fine-tuning stage as well as initial pretraining. The ViT-H/14 experiment scales to roughly 13 billion seen pairs and reports 81.1% zero-shot ImageNet in the run with the smaller budget.

CLIPA-v2 asks whether the strategy for using fewer tokens can also be applied after the main pretraining stage. The paper shortens the fine-tuning inputs and scales the number of pairs seen, then measures the resulting balance on zero-shot ImageNet. This yields a useful comparison with OpenCLIP when training resources are limited, but the reported dollar budgets depend on the authors' compute assumptions. The transferable principle is to budget input tokens across both stages of training.

</details>

#### MetaCLIP (2023) · [Paper](https://arxiv.org/abs/2309.16671) · [Code](https://github.com/facebookresearch/MetaCLIP) · [Weights](https://huggingface.co/facebook/metaclip-h14-fullcc2.5b)

Works out how CLIP's training data was curated and publishes the method.

<details>
<summary>Details</summary>

MetaCLIP matches raw web captions to a concept vocabulary and balances frequencies during sampling. With the architecture and training settings held fixed, the curated 400M set improves zero-shot ImageNet over the original CLIP data recipe.

The pipeline starts with a vocabulary of visual concepts and uses the caption text to associate raw image–text pairs with those concepts. Balancing the web pool by those matches restrains the dominance of common concepts and makes rarer ones easier to retain. The paper studies the effect at matched model and training settings so the comparison isolates the data recipe as much as possible. The published curation procedure enables reproduction without requiring an existing external model to score every candidate pair.

</details>

#### DFN (2023) · [Paper](https://arxiv.org/abs/2309.17425) · [Weights](https://huggingface.co/apple/DFN5B-CLIP-ViT-H-14-378)

Trains a separate network to filter the data used for CLIP.

<details>
<summary>Details</summary>

DFN evaluates filters by the quality of the datasets they create. A filter trained on a small corpus of carefully selected examples can yield better CLIP training data than a filter with higher ImageNet accuracy.

A DFN scores candidate images and captions before they reach a larger training run. The authors use the downstream model trained on the selected data as the judge of a filter, then compare filter sources, sizes, and training distributions. They find cases in which filters with weaker standalone classification scores select better web corpora. The paper reports 84.4% zero-shot ImageNet with a ViT-H trained on DFN-5B and publishes DFN-2B to make further curation experiments easier.

</details>

#### SILC (2023) · [Paper](https://arxiv.org/abs/2310.13355) · [Weights](https://drive.google.com/drive/folders/1Q0yckj6kWaqaa83winGLNc8kpy-Zp-mO) · [Official](https://github.com/google-research/silc)

Adds local-to-global self-distillation to CLIP for better dense features.

<details>
<summary>Details</summary>

SILC distills correspondences from a moving-average teacher across local and global crops while retaining image-text contrastive learning. The added objective improves dense transfer, including zero-shot and open-vocabulary segmentation.

SILC uses a teacher that sees only images and supplies targets for local crops. Matching these targets encourages patches to retain object and boundary information that a global caption objective can overlook. The contrastive branch still trains the shared image and text spaces for retrieval and classification. The paper tests the combination on multiple dense benchmarks and compares it with alternatives trained on images alone or with captions. The distinction matters when a single backbone needs to support both pooled embeddings and spatial prediction.

</details>

#### EVA-CLIP-18B (2024) · [Paper](https://arxiv.org/abs/2402.04252) · [Code](https://github.com/baaivision/EVA/tree/master/EVA-CLIP-18B) · [Weights](https://huggingface.co/BAAI/EVA-CLIP-18B)

Scales an open CLIP model to 18B parameters.

<details>
<summary>Details</summary>

EVA-CLIP scales to 18B parameters while holding the underlying corpus at roughly two billion pairs. Across 27 classification benchmarks, the authors report 80.7% mean zero-shot top-1 after six billion seen samples.

The vision side follows EVA's strategy of initializing a stronger backbone from an earlier representation aligned with language and scaling it further with contrastive training. The data pool draws on LAION-2B and COYO, so the paper can examine whether more model capacity still pays off with the underlying pool held fixed. The mean over 27 classification benchmarks gives a broader view than ImageNet alone. It still reflects classification and leaves open whether the extra parameters are justified for a particular retrieval or dense prediction system.

</details>

#### Long-CLIP (2024) · [Paper](https://arxiv.org/abs/2403.15378) · [Code](https://github.com/beichenzbc/Long-CLIP) · [Weights](https://huggingface.co/BeichenZhang/LongCLIP-L)

Raises CLIP's limit of 77 text tokens to support long captions.

<details>
<summary>Details</summary>

Long-CLIP stretches positional embeddings to 248 tokens and uses feature matching to preserve compatibility with the original CLIP space. Fine-tuning on images paired with long captions improves detailed image retrieval.

Longer text creates two problems for CLIP. Its learned positions only cover a short sequence, and a new text tower can drift away from the embeddings that existing pipelines expect. Long-CLIP adapts the positions and adds a loss that preserves the original features during training on long descriptions. The paper measures retrieval with both long and short captions and includes experiments replacing CLIP in downstream image generation. Longer context is especially useful when the query distinguishes an image by several attributes or relationships.

</details>

#### LocCa (2024) · [Paper](https://arxiv.org/abs/2403.19596)

Captioning pretraining that also predicts bounding box coordinates.

<details>
<summary>Details</summary>

LocCa uses the same decoder to describe a given box or predict a box for a phrase. This makes location part of caption pretraining and improves downstream localization while retaining performance on global tasks.

LocCa phrases grounding as a sequence prediction problem. The decoder can produce text after reading coordinates or generate location tokens when given a phrase, so pretraining teaches the visual tower to retain information about where an object appears. The paper compares this with standard captioning on recognition of entire images and localization tasks. The largest benefit is on tasks that need a location, making LocCa a way to improve the usefulness of frozen patch features for grounding.

</details>

#### ViTamin (2024) · [Paper](https://arxiv.org/abs/2404.02132) · [Code](https://github.com/Beckschen/ViTamin) · [Weights](https://huggingface.co/jienengchen/ViTamin-XL-384px) · [Official](https://www.jienengchen.com/vitamin.html)

A hybrid backbone that combines convolution and attention for vision-language training.

<details>
<summary>Details</summary>

ViTamin evaluates modern backbones again under CLIP training and uses convolutions for early fine spatial features and transformers for later stages. The 436M ViTamin-XL reports 82.9% zero-shot ImageNet accuracy.

The architecture search question is which design choices from visual recognition remain useful when a backbone is trained on image–text pairs. ViTamin uses convolutional processing while feature maps are large, followed by attention for global interactions at lower resolution. The experiments vary feature resolution, model capacity, and data scale. Along with ImageNet, the authors evaluate retrieval, open-vocabulary detection and segmentation, and transfer to multimodal models. The XL score compares specific released recipes with different model and data budgets.

</details>

#### CLOC (2024) · [Paper](https://arxiv.org/abs/2410.02746)

Adds a region-text contrastive loss to CLIP for better localization.

<details>
<summary>Details</summary>

CLOC automatically generates spatially grounded captions and trains region embeddings against their paired phrases alongside global CLIP supervision. This enables text queries to score individual regions in a shared embedding space.

CLOC generates local supervision by pairing boxes with descriptions drawn from a visually enriched captioning pipeline. During training, a separate region-text component aligns pooled features from those regions while the usual CLIP objective aligns the whole image. The result is a visual backbone that can assign semantic meaning to regions at inference. The paper evaluates region retrieval and localization in addition to global tasks, which exposes whether stronger region grounding comes at a cost to the base retrieval model.

</details>

#### TIPS (2024) · [Paper](https://arxiv.org/abs/2410.16512) · [Code](https://github.com/google-deepmind/tips/blob/main/pytorch/image_encoder.py) · [Weights](https://huggingface.co/google/tipsv1-g14) · [Official](https://gdm-tips.github.io/)

Combines image-text training with masked image modeling for spatially aware features.

<details>
<summary>Details</summary>

TIPS mixes generated spatial descriptions with web captions and adds a masked prediction objective trained on images alone. The paper evaluates the same frozen encoder on tasks involving individual pixels and whole images across 16 datasets.

Generated captions contribute more explicit references to object position and appearance than many short web captions. Mixing the two sources keeps the diversity of web data while providing a stronger signal for dense tasks. The image branch also learns local features through masked training. The study uses the same pretrained model without adaptation to test global similarity and spatial features. This matters when evaluating whether an encoder aligned with language can replace separate specialist backbones.

</details>

#### SuperClass (2024) · [Paper](https://arxiv.org/abs/2411.03313) · [Code](https://github.com/x-cls/superclass)

Uses caption tokens directly as classification labels and needs no text encoder.

<details>
<summary>Details</summary>

SuperClass tokenizes captions and trains the image model to predict tokens from the caption. The classification objective needs no learned language tower, and the authors test the resulting features in vision tasks and multimodal models.

A caption provides a set of token labels, and the visual backbone predicts those labels with a classification head. This removes the need to encode every caption in a second tower or to construct a batchwise contrastive matrix. As a result, the trained vision representation is primarily a backbone for transfer, with the text prediction head serving as training supervision. The authors compare objectives on conventional classification and visual language model benchmarks to test how much of CLIP's utility comes from the labels already present in captions.

</details>

#### LLM2CLIP (2024) · [Paper](https://arxiv.org/abs/2411.04997) · [Code](https://github.com/microsoft/LLM2CLIP) · [Weights](https://huggingface.co/microsoft/LLM2CLIP-Openai-L-14-336) · [Official](https://microsoft.github.io/LLM2CLIP/)

Pairs CLIP's vision encoder with a language model adapted to produce text embeddings. Handles longer, more complex captions.

<details>
<summary>Details</summary>

LLM2CLIP first adapts a language model for discriminative caption embeddings, then connects it to a pretrained CLIP image encoder with a light adapter. The paper evaluates retrieval with both short and long captions.

The key challenge is that a generative language model's hidden states do not automatically separate similar captions well enough for retrieval. The paper first trains the language model to produce discriminative sentence representations. A lightweight alignment stage then matches those representations with the existing CLIP vision model using a few million pairs. The evaluation covers short captions, long captions, and different languages, as well as transfer to tasks that use images alone. This is an upgrade path for an existing visual tower, with the language encoder supplying richer semantics.

</details>

#### AIMv2 (2024) · [Paper](https://arxiv.org/abs/2411.14402) · [Code](https://github.com/apple-aiml-research/ml-aim/tree/main/aim-v2) · [Weights](https://huggingface.co/apple/aimv2-large-patch14-224)

Pairs the encoder with an autoregressive decoder that generates image patches and text tokens.

<details>
<summary>Details</summary>

AIMv2 learns features by conditioning one autoregressive decoder on visual tokens to predict pixels and text. The paper reports 89.5% ImageNet accuracy with the 3B encoder frozen and evaluates spatial grounding as well.

The training decoder predicts visual patches and text tokens in one sequence conditioned on the image representation. This setup uses the captions without requiring a separately indexed text tower for every training example. The resulting visual encoder can be frozen for classification or connected to a multimodal decoder. The paper evaluates grounding and image understanding against contrastive baselines at several sizes. Those experiments establish the usefulness of the learned features separately from the ability of the pretraining decoder to reconstruct its targets.

</details>

#### CLIPS (2024) · [Paper](https://arxiv.org/abs/2411.16828) · [Code](https://github.com/UCSC-VLAA/CLIPS) · [Weights](https://huggingface.co/UCSC-VLAA/ViT-H-14-CLIPS-224-Recap-DataComp-1B) · [Official](https://ucsc-vlaa.github.io/CLIPS/)

Trains on synthetic captions. Using only part of each caption works better than the full text.

<details>
<summary>Details</summary>

CLIPS samples partial descriptions from detailed synthetic captions so the text encoder sees concise supervision. The paper evaluates the resulting encoder on Flickr30K, COCO retrieval, and as a visual backbone for LLaVA.

Full synthetic captions often list many objects, attributes, and background details at once. CLIPS samples shorter pieces so an image can be paired with more focused language while detailed synthetic descriptions still contribute supervision across training. The authors compare caption strategies on zero-shot retrieval and test the resulting backbone inside LLaVA. These experiments matter because the best caption for describing an image in prose is not necessarily the best unit to use for contrastive alignment.

</details>

#### dino.txt (2024) · [Paper](https://arxiv.org/abs/2412.16334) · [Code](https://github.com/facebookresearch/dinov2/blob/main/dinov2/hub/dinotxt.py) · [Weights](https://github.com/facebookresearch/dinov2#pretrained-heads---zero-shot-tasks-with-dinotxt)

Trains a text encoder to match frozen DINOv2 features at both image and patch level.

<details>
<summary>Details</summary>

dino.txt aligns language to a representation that combines the global class token with pooled patch tokens. Curation using images and text supports both zero-shot classification and open-vocabulary segmentation with a frozen DINOv2 backbone.

A straightforward locked-image recipe can align text with a global DINOv2 feature while leaving individual patches poorly aligned to words. The paper adapts the readout and uses multimodal data curation to improve that balance. The text tower is trained without updating the self-supervised image backbone, which keeps its visual features available for other tasks. Tests for open-vocabulary segmentation and zero-shot recognition distinguish the benefit of language alignment from the dense capabilities already present in DINOv2.

</details>

#### SigLIP 2 (2025) · [Paper](https://arxiv.org/abs/2502.14786) · [Code](https://github.com/google-research/big_vision/blob/main/big_vision/configs/proj/image_text/SigLIP2_demo.ipynb) · [Weights](https://huggingface.co/google/siglip2-so400m-patch14-384) · [Official](https://google-research.github.io/big_vision/big_vision/configs/proj/image_text/README_siglip2.html)

Adds captioning, self-distillation, masked prediction and multilingual data to SigLIP. NaFlex variants keep the native aspect ratio.

<details>
<summary>Details</summary>

SigLIP 2 combines additional dense supervision with a multilingual data mixture and online curation. NaFlex variants retain native aspect ratio within a token budget, which is useful for documents and other inputs with a rectangular aspect ratio.

The recipe adds decoder supervision and dense self-supervised targets to the original pairwise loss, with online data selection later in training. Global classification and retrieval benefit alongside localization and use inside vision-language models. The report releases B, L, So400m, and g sizes, plus options with a fixed resolution or a variable aspect ratio. NaFlex is useful when a square resize would distort text or waste much of the patch budget. The choice still depends on how a downstream model handles variable token counts.

</details>

#### TULIP (2025) · [Paper](https://arxiv.org/abs/2503.15485) · [Code](https://github.com/tulip-berkeley/open_clip) · [Weights](https://github.com/tulip-berkeley/open_clip#model-checkpoints) · [Official](https://tulip-berkeley.github.io/)

A compatible replacement for CLIP trained with extra image-image, text-text and reconstruction losses.

<details>
<summary>Details</summary>

TULIP adds contrastive learning between views of images and multimodal generative training to image-text alignment. Its evaluations include visual reasoning about small details and few-shot linear probing on microscopy images.

TULIP uses image–image comparisons to retain distinctions that may be absent from the associated captions. Supervision on text and reconstruction give additional paths for information beyond global image–text similarity. The paper examines visually similar images and evaluates the resulting encoder as part of a multimodal language model. Its microscopy and MMVP experiments are useful checks on whether a higher zero-shot classification score also improves perception of fine visual detail.

</details>

#### Perception Encoder (2025) · [Paper](https://arxiv.org/abs/2504.13181) · [Code](https://github.com/facebookresearch/perception_models/tree/main/apps/pe) · [Weights](https://huggingface.co/facebook/PE-Core-L14-336) · [Official](https://ai.meta.com/blog/meta-fair-updates-perception-localization-reasoning/)

Shows that the best features of a contrastive model are in its intermediate layers. Comes with versions tuned for language models and dense prediction.

<details>
<summary>Details</summary>

Perception Encoder identifies layers that specialize in language and spatial information. Separate language and spatial alignment recipes surface those features for tasks such as document question answering, tracking, and depth estimation.

The core model trains with a carefully scaled contrastive recipe and includes a video refinement stage. The authors probe many layers and discover that the features best suited to spatial tasks or to a language model are often buried within the network. The two aligned variants make those different intermediate capabilities accessible at the output. PEcore, PElang, and PEspatial consequently answer different downstream needs, and the paper provides separate tests for video recognition, visual QA, detection, and depth.

</details>

#### OpenVision (2025) · [Paper](https://arxiv.org/abs/2505.04601) · [Code](https://github.com/UCSC-VLAA/OpenVision#model-usage) · [Weights](https://huggingface.co/UCSC-VLAA/openvision-vit-large-patch14-224) · [Official](https://ucsc-vlaa.github.io/OpenVision/)

Fully open encoders in sizes from 5.9M to 632M parameters.

<details>
<summary>Details</summary>

OpenVision trains on Recap-DataComp-1B with an open recipe and evaluates its checkpoints plugged into LLaVA. The range from small to large backbones lets multimodal developers trade embedding quality against inference cost.

The data and training setup are part of the contribution because they make it possible to retrain the family or test another architecture under a comparable recipe. The authors build on open recaptioned data and evaluate lightweight and larger encoder options in a common multimodal setup. The results are most relevant when choosing a visual tower to connect to a language model. In that use case, the end-to-end accuracy and token cost matter alongside standalone embedding quality.

</details>

#### FG-CLIP (2025) · [Paper](https://arxiv.org/abs/2505.05071) · [Code](https://github.com/360CVGroup/FG-CLIP/tree/v1.0) · [Weights](https://huggingface.co/qihoo360/fg-clip-large)

Trains on long captions, region annotations and hard negatives for alignment of visual details with text.

<details>
<summary>Details</summary>

FG-CLIP adds global supervision from detailed captions and local alignment with region descriptions. Hard negatives that differ in subtle attributes teach the encoder to distinguish closely related descriptions.

The model learns alignment at multiple scales, with captions for entire images for global semantics and boxes paired with phrases for local semantics. The hard-negative examples are designed to be plausible descriptions with an incorrect attribute or relation. This makes it harder to solve the contrastive task by recognizing only the broad scene. The authors evaluate long and short caption retrieval, matching based on visual details, and open-vocabulary detection, providing a check that improved discrimination transfers beyond the training construction.

</details>

#### MetaCLIP 2 (2025) · [Paper](https://arxiv.org/abs/2507.22062) · [Code](https://github.com/facebookresearch/MetaCLIP) · [Weights](https://huggingface.co/facebook/metaclip-2-worldwide-giant)

Trains CLIP from scratch on web data in many languages without losing accuracy in English.

<details>
<summary>Details</summary>

MetaCLIP 2 extends curation based on visual concepts and training from scratch to multilingual web data. Controlled ablations report that English data and data in other languages can improve each other's results under the proposed recipe.

The study expands the curation vocabulary and balancing strategy to a worldwide image–text pool. A series of controlled ablations examines which choices let data in multiple languages improve English retrieval and classification too. The model is trained from scratch, so the results address how to build a multilingual corpus and compute budget together. The paper compares training on English data alone and multilingual training under the same evaluation settings, with results broken down by benchmark.

</details>

#### OpenVision 2 (2025) · [Paper](https://arxiv.org/abs/2509.01644) · [Code](https://github.com/UCSC-VLAA/OpenVision#-how-to-load-converted-vision-encoder) · [Weights](https://huggingface.co/UCSC-VLAA/openvision2-vit-large-patch14-224-vision-only) · [Official](https://ucsc-vlaa.github.io/OpenVision2/)

Drops the text encoder and contrastive loss and trains with captioning only.

<details>
<summary>Details</summary>

OpenVision 2 keeps only the captioning objective and compares its features inside multimodal models. For ViT-L/14, the paper reports a drop from 83 to 57 training hours and from 24.5 to 13.8 GB in memory usage.

A caption decoder provides the training signal while the vision tower learns reusable image tokens. Eliminating the separate text encoder and batchwise contrastive objective leaves more memory for larger batches and allows the family to scale beyond the original OpenVision sizes. The evaluation measures these visual features once connected to multimodal models. The simplified architecture is aimed at users selecting a visual backbone for a VLM. Independent text embeddings for dual-tower search require a separate text model.

</details>

#### FG-CLIP 2 (2025) · [Paper](https://arxiv.org/abs/2510.10921) · [Code](https://github.com/360CVGroup/FG-CLIP) · [Weights](https://huggingface.co/qihoo360/fg-clip2-base) · [Official](https://research.360.cn/en/products/fg-clip)

A bilingual English and Chinese model for alignment of visual details with text.

<details>
<summary>Details</summary>

FG-CLIP 2 aligns English and Chinese descriptions to full images and regions over two training stages. It introduces a Chinese benchmark with retrieval using long captions and classification of regions.

Training progresses from broad image–text alignment to more detailed contrasts involving longer descriptions and localized phrases. The paper evaluates both languages on shared task types and adds a Chinese test set where deciding which box or caption matches requires distinguishing similar details. This setup is useful because benchmarks that cover only English undermeasure the bilingual training goal. For deployment, the encoder is most directly applicable to search or grounding in English and Chinese inputs.

</details>

#### OpenVision 3 (2026) · [Paper](https://arxiv.org/abs/2601.15369) · [Code](https://github.com/UCSC-VLAA/OpenVision/blob/main/openvision3_test.py) · [Weights](https://huggingface.co/UCSC-VLAA/openvision3-vit-large-patch2-32) · [Official](https://ucsc-vlaa.github.io/OpenVision3/)

Trains a ViT on VAE latents with reconstruction, captioning and contrastive losses, for both understanding and generation.

<details>
<summary>Details</summary>

OpenVision 3 feeds compressed VAE latents into a ViT and learns features for both reconstruction and language alignment. The authors test the representation in LLaVA and as conditioning for image generation.

The VAE performs the early compression, and a ViT converts the latent grid into visual tokens with multiple uses. Reconstruction encourages those features to retain image detail, while captioning and contrastive supervision encourage semantic structure that a language model can consume. The paper tests the understanding route with LLaVA and the generation route with image synthesis. This separates two requirements that are usually measured on different backbones and tests how well a shared representation satisfies both.

</details>

#### TIPSv2 (2026) · [Paper](https://arxiv.org/abs/2604.12012) · [Code](https://github.com/google-deepmind/tips/blob/main/pytorch/image_encoder.py) · [Weights](https://huggingface.co/google/tipsv2-b14) · [Official](https://gdm-tipsv2.github.io/)

Uses distillation of patch features and a modified iBOT loss to align patches with text.

<details>
<summary>Details</summary>

TIPSv2 distills patch features and extends iBOT so that visible tokens also contribute to its loss. It samples captions at different levels of detail and evaluates dense alignment alongside global classification and retrieval.

TIPSv2 treats patch–text alignment as a measurable bottleneck and changes the self-supervised branch accordingly. Adding unmasked patches to iBOT supervision increases the learning signal across the visible grid. The teacher update and caption sampling policies also change, so the complete recipe combines visual and language improvements. Evaluation across 20 datasets spans dense and global outputs. The changes to patch supervision are particularly relevant when spatial features will be queried with text.

</details>

#### GenLIP (2026) · [Paper](https://arxiv.org/abs/2605.00809) · [Code](https://github.com/YanFangCS/GenLIP) · [Weights](https://huggingface.co/YanFang/GenLIP-So16-224) · [Official](https://yanfangcs.github.io/vitspeak/)

Trains a ViT to predict caption tokens directly, without a contrastive loss or a separate text decoder.

<details>
<summary>Details</summary>

GenLIP uses one transformer for visual tokens and autoregressive caption prediction. Continued training at several resolutions while preserving the original aspect ratio adapts the resulting visual encoder for multimodal language models.

The shared Transformer sees visual tokens first and learns to predict caption tokens conditioned on them. Its objective resembles the autoregressive prediction used by the language model that will later receive its features. The report compares variants that vary data and model scale, then continues training with several image resolutions. It also tests initialization from a language model and finds that this choice alone does not reliably improve frozen visual representations. The main contribution is a compact encoder training setup for multimodal transfer.

</details>

#### LeVLJEPA (2026) · [Paper](https://arxiv.org/abs/2607.00784) · [Code](https://github.com/MLO-lab/LeVLJEPA) · [Weights](https://huggingface.co/lukaskuhn/LeVLJEPA-ViT-B-DataComp-200k) · [Official](https://levljepa.github.io/)

Vision-language pretraining by cross-modal prediction, without negative pairs.

<details>
<summary>Details</summary>

LeVLJEPA predicts features of matched image-text pairs with stop-gradient targets and a regularizer for each modality. Its experiments report better dense segmentation and frozen multimodal transfer while retaining comparable results with a linear probe on global features.

Training takes an image and its caption and learns predictors that map between their latent representations. Stop-gradient targets stabilize the two branches, and distributional regularization keeps their features informative without constructing negative pairs. The paper checks the resulting features under two language models and with segmentation and linear probes. The reported gains are stronger for dense understanding and multimodal QA than for global linear classification, which gives a concrete reason to consider the objective when spatial detail is the priority.

</details>

#### Clipstral (2026) · [Paper](https://arxiv.org/abs/2611.40240) · [Code](https://github.com/mistral/mistral-multimodal-embed) · [Weights](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) · [Official](https://mistral.ai/news/mistral-multimodal-embed/)

A 1.2B dual encoder for images, video and multilingual text at native resolution. Released as Mistral Multimodal Embed 1B.

<details>
<summary>Details</summary>

Clipstral encodes images and video at variable resolutions alongside long multilingual queries. The paper introduces V*-classification to test whether zero-shot embeddings retain small details in images at high resolution.

The visual side accepts images and video at variable resolutions, while the text side handles longer multilingual queries. Their outputs are scored as embeddings for retrieval and classification with prompts. The paper distinguishes general semantic alignment from sensitivity to small objects in an image at high resolution through V*-classification. This matters when a familiar global retrieval benchmark cannot show whether resizing has erased the only evidence needed to identify an attribute or answer a query.

</details>

#### SdLIP (2026) · [Paper](https://arxiv.org/abs/2612.02243) · [Code](https://github.com/hku-sail/SdLIP) · [Weights](https://huggingface.co/almoonysl/SdLIP-300M-256px-pretrain) · [Official](https://almoonysl.github.io/projects/sdlip)

Aligns a small set of extra tokens with captions and keeps the patch tokens for spatial detail.

<details>
<summary>Details</summary>

SdLIP applies caption supervision to learned composer tokens and spatial alignment to patch tokens inherited from a self-supervised backbone. The authors evaluate this split on depth, segmentation, VQA, and robot tasks.

The small set of composer tokens can attend to the patch grid and learn the overall meaning of the caption. Patch tokens also learn to match a spatial teacher, preserving a representation that depth and segmentation heads can use. The two outputs give a practical way to expose different features to a downstream model. The authors compare against DINOv3 for spatial tasks and SigLIP 2 for general visual QA. The resulting balance is measured in the combined system, including robot learning evaluations.

</details>

## Self-Supervised Encoders

Encoders trained without captions or labels. Their patch features work well for segmentation, depth estimation and matching.

### Contrastive and Self-Distillation

#### MoCo (2019) · [Paper](https://arxiv.org/abs/1911.05722) · [Code (archived)](https://github.com/facebookresearch/moco/tree/132aea9da9bb995a411c915c0420be3db62052f3) · [Weights](https://github.com/facebookresearch/moco/tree/132aea9da9bb995a411c915c0420be3db62052f3#models)

Contrastive learning with a momentum encoder and a queue of negatives.

<details>
<summary>Details</summary>

MoCo stores past keys in a queue and updates the key encoder as a moving average of the query encoder. This keeps a large contrastive dictionary reasonably consistent without tying its size to the batch.

The mechanism separates the query encoder, which receives gradient updates, from the key encoder, which follows it gradually. Keys from earlier batches remain useful for contrastive learning because their encoder changes relatively slowly. When new keys enter the queue, the oldest leave. This gets many negatives without storing a recent embedding for every training image, and the authors evaluate transfer beyond ImageNet with detection and segmentation heads.

</details>

#### SimCLR (2020) · [Paper](https://arxiv.org/abs/2002.05709) · [Code (archived)](https://github.com/google-research/simclr) · [Official](https://research.google/blog/advancing-self-supervised-and-semi-supervised-learning-with-simclr/)

A simple contrastive framework built on strong augmentation and a projection head.

<details>
<summary>Details</summary>

SimCLR makes positive pairs from two augmentations of an image and uses other batch examples as negatives. Its ablations highlight the role of augmentation composition and a nonlinear projection head that is dropped for downstream use.

The projection head changes which features the contrastive loss sees. Training applies the loss to the projected vectors, while evaluation can use the encoder features before projection. Random cropping and color distortion together create a stronger learning signal than either augmentation alone in the reported ablations. The paper also varies batch size and training length and evaluates performance with limited labels. These choices became important baselines for later self-supervised vision systems.

</details>

#### MoCo v2 (2020) · [Paper](https://arxiv.org/abs/2003.04297) · [Code (archived)](https://github.com/facebookresearch/moco/tree/132aea9da9bb995a411c915c0420be3db62052f3) · [Weights](https://github.com/facebookresearch/moco/tree/132aea9da9bb995a411c915c0420be3db62052f3#models)

Improves MoCo with a nonlinear projection head and stronger image augmentation while keeping the same queue of negatives.

<details>
<summary>Details</summary>

MoCo v2 still compares two views of an image against a queue of features from a slowly updated encoder. A small MLP now projects the pooled ResNet features into the space where the contrastive loss is computed. Training also adds Gaussian blur and a cosine learning rate schedule. For a linear probe, the authors discard the MLP and use the pooled features directly.

After 200 epochs of pretraining, a linear classifier on the frozen ResNet-50 reached 67.5% accuracy on ImageNet, up from 60.6% for MoCo v1. The projection head accounted for much of that gain. Stronger augmentation had a larger effect on object detection when the authors fine-tuned the backbone on PASCAL VOC.

</details>

#### BYOL (2020) · [Paper](https://arxiv.org/abs/2006.07733) · [Code](https://github.com/google-deepmind/deepmind-research/tree/master/byol) · [Weights](https://github.com/google-deepmind/deepmind-research/tree/master/byol#pretraining)

Predicts the features of a slowly updated copy of the network, without negative pairs.

<details>
<summary>Details</summary>

BYOL trains a predictor on one augmented view to match a target network on another. The target is a moving average of the online network, and a frozen ResNet-50 reaches 74.3% ImageNet linear accuracy.

The online network contains an encoder, a projector, and a predictor. The target contains the first two components and is updated from the online weights through an exponential moving average. Prediction goes across two augmentations of the same image, with gradients applied only to the online side. The paper evaluates linear classification, semi-supervised transfer, and downstream adaptation. The practical result is that a queue of negative examples and a large set of explicit mismatched pairs are unnecessary for this recipe.

</details>

#### SwAV (2020) · [Paper](https://arxiv.org/abs/2006.09882) · [Code (archived)](https://github.com/facebookresearch/swav) · [Weights](https://github.com/facebookresearch/swav#model-zoo) · [Official](https://ai.meta.com/blog/high-performance-self-supervised-image-classification-with-contrastive-clustering/)

Predicts the cluster assignment of one view from another. Introduced multi-crop augmentation.

<details>
<summary>Details</summary>

SwAV uses a balanced online assignment to learned prototypes and swaps the assignment targets between views. Mixing small and large crops allows more views per image at modest additional compute.

SwAV turns the representation of each crop into an assignment over prototypes and asks another crop of the same image to predict that assignment. The assignments are balanced across examples to avoid sending every crop to one prototype. A mixture of large views and inexpensive small crops broadens the context seen per training image. The resulting backbone can be used with its original feature space, with prototype assignment serving as temporary supervision during pretraining.

</details>

#### SimCLRv2 (2020) · [Paper](https://arxiv.org/abs/2006.10029) · [Code (archived)](https://github.com/google-research/simclr)

Scales SimCLR pretraining and uses self-distillation to transfer the resulting models to settings with few labeled examples.

<details>
<summary>Details</summary>

SimCLRv2 studies deeper and wider ResNets, a deeper projection head and a memory of negatives. The recipe first pretrains on unlabeled images, then fine-tunes with a small labeled subset and distills predictions from that model on unlabeled data.

For frozen image features, use the pooled ResNet representation before the projection and classifier heads. After distillation into a ResNet-50, the authors report 73.9% ImageNet top-1 with only 1% of labels.

</details>

#### SimSiam (2020) · [Paper](https://arxiv.org/abs/2011.10566) · [Code (archived)](https://github.com/facebookresearch/simsiam) · [Weights](https://github.com/facebookresearch/simsiam#models-and-logs)

A Siamese network without negative pairs, large batches or a momentum encoder. A stop-gradient prevents collapse.

<details>
<summary>Details</summary>

SimSiam shares a backbone across two image views and adds a predictor on one branch. Removing the stop-gradient from the target branch causes collapse in the authors' experiments.

The two branches share encoder weights, and one branch predicts the other branch's embedding from an augmented view. The target is detached from the gradient computation even though its weights are shared. The authors compare this version with a symmetric update and show how quickly the latter can collapse. The work is a controlled demonstration of how much the mechanics of optimization matter in self-supervision. Its empirical explanation is distinct from proof that stop-gradient prevents collapse in every setup.

</details>

#### Barlow Twins (2021) · [Paper](https://arxiv.org/abs/2103.03230) · [Code (archived)](https://github.com/facebookresearch/barlowtwins) · [Weights](https://github.com/facebookresearch/barlowtwins#pretrained-model)

Avoids collapse by reducing redundancy between embedding dimensions.

<details>
<summary>Details</summary>

Barlow Twins pushes cross-correlation between paired augmentations toward the identity. The diagonal encourages matching features across views, and the off-diagonal penalty discourages different feature dimensions from carrying redundant information.

For each batch, the model estimates correlations between every pair of embedding dimensions across two distorted views of the input. A diagonal target enforces consistency across views, while penalties elsewhere distribute information across dimensions. This objective is computed on projected features, and the backbone can be evaluated separately on downstream tasks. The paper studies its sensitivity to batch size and embedding width and reports strong ImageNet results with few labels.

</details>

#### MoCo v3 (2021) · [Paper](https://arxiv.org/abs/2104.02057) · [Code (archived)](https://github.com/facebookresearch/moco-v3) · [Weights](https://github.com/facebookresearch/moco-v3/blob/main/CONFIG.md)

Studies training instability in self-supervised ViTs and how to reduce it.

<details>
<summary>Details</summary>

MoCo v3 studies why self-supervised ViTs can produce acceptable scores despite unstable optimization. Freezing the random patch projection improves stability in the reported runs and reveals stronger linear evaluation results.

The experiments compare self-supervised combinations under a common ViT setup and inspect the optimization curves, where brief drops can reveal unstable runs that still produce plausible final scores. The authors trace some failures to the early patch embedding layer and try stopping gradients into its projection weights. They also examine the optimizer, model size, and batch size. This work is useful for reproducing a training run because a final score from a linear probe can conceal instability during pretraining.

</details>

#### DINO (2021) · [Paper](https://arxiv.org/abs/2104.14294) · [Code (archived)](https://github.com/facebookresearch/dino) · [Weights](https://huggingface.co/facebook/dino-vitb16) · [Official](https://ai.meta.com/blog/dino-paws-computer-vision-with-self-supervised-transformers-and-10x-more-efficient-training/)

Self-distillation with no labels. Its attention maps reveal object boundaries.

<details>
<summary>Details</summary>

DINO matches a student to a centered, sharpened moving-average teacher across crops. The paper finds that ViTs with small patches learn useful object boundaries and strong nearest-neighbor classifiers without labels.

The student sees multiple augmented views, including small crops, while the teacher produces targets from larger crops. Sharpening and centering the teacher output keep the target distributions over prototypes useful without class labels. This recipe also highlights an architectural effect. With small ViT patches, attention from the class token often captures coherent objects and boundaries. The paper evaluates nearest-neighbor classification as a direct test of the learned embedding geometry, in addition to linear classification and transfer.

</details>

#### VICReg (2021) · [Paper](https://arxiv.org/abs/2105.04906) · [Code (archived)](https://github.com/facebookresearch/vicreg) · [Weights](https://github.com/facebookresearch/vicreg#pre-trained-models)

A loss with separate variance, invariance and covariance terms that prevents collapse.

<details>
<summary>Details</summary>

VICReg matches embeddings across views, enforces a minimum standard deviation per dimension, and penalizes covariance across dimensions. The authors also test adding the variance term to other self-supervised methods.

The variance term keeps features spread across a batch, while the invariance term pulls representations from matching views together. Covariance regularization helps retain information across dimensions by discouraging redundant feature directions. The three terms can be inspected and adjusted separately. The authors test the full objective and add individual terms to existing methods. For downstream evaluation, the backbone supplies transferable embeddings while the regularization operates on the training representation.

</details>

#### VICRegL (2022) · [Paper](https://arxiv.org/abs/2210.01571) · [Code (archived)](https://github.com/facebookresearch/VICRegL) · [Weights](https://github.com/facebookresearch/VICRegL#pre-trained-models) · [Official](https://ai.meta.com/research/publications/vicregl-self-supervised-learning-of-local-visual-features/)

Extends VICReg to learn which regions correspond across two crops of an image.

<details>
<summary>Details</summary>

Two crops can show the same object at different positions and scales. VICRegL matches local features using both their similarity and the known geometry of the crops. It trains these pairs alongside the pooled image vectors, so the same backbone can provide a spatial map for segmentation or a single vector for classification.

After 300 epochs of pretraining, a linear segmentation head on a frozen ResNet-50 reached 54.0 mIoU on Pascal VOC with VICRegL, up from 47.8 with VICReg. ImageNet accuracy with a linear classifier changed little, from 71.5% to 71.2%.

</details>

#### DINOv2 (2023) · [Paper](https://arxiv.org/abs/2304.07193) · [Code](https://github.com/facebookresearch/dinov2) · [Weights](https://huggingface.co/facebook/dinov2-giant) · [Official](https://ai.meta.com/blog/dino-v2-computer-vision-self-supervised-learning/)

Reusable visual features trained on 142M curated images.

<details>
<summary>Details</summary>

DINOv2 combines self-distillation on the global embedding with masked patch supervision and distills a teacher with a billion parameters into smaller encoders. Frozen features are evaluated for image retrieval, segmentation, and monocular depth.

The training set is curated through retrieval and deduplication to cover diverse image distributions at large scale. DINOv2 combines self-supervision for global and patch features and distributes its teacher's capabilities across checkpoint sizes through distillation. In use, the class token can supply an image descriptor and the spatial token grid can drive a dense head. Evaluations on retrieval, semantic segmentation, and depth show why choosing the output representation matters even when the backbone stays frozen.

</details>

#### Registers (2023) · [Paper](https://arxiv.org/abs/2309.16588) · [Code](https://github.com/facebookresearch/dinov2) · [Weights](https://huggingface.co/facebook/dinov2-with-registers-giant)

Adds extra input tokens that remove artifacts from ViT feature maps.

<details>
<summary>Details</summary>

Registers give ViTs dedicated tokens for internal computation. This removes tokens with unusually large norms that otherwise appear in image regions with little visual information, producing smoother maps for dense tasks and object discovery.

The authors identify patch tokens with large norms in visually uninformative locations and argue that the network is using those positions as working space. Adding a small number of learned tokens gives it a dedicated place for that computation. Those registers participate in attention during forward passes and can be excluded when reading spatial features. The experiments cover supervised and self-supervised backbones, showing why spatial artifacts can affect zero-shot object discovery even when the global representation works well.

</details>

#### Web-SSL (2025) · [Paper](https://arxiv.org/abs/2504.01017) · [Code](https://github.com/facebookresearch/webssl) · [Weights](https://huggingface.co/facebook/webssl-dino7b-full8b-518) · [Official](https://davidfan.io/webssl/)

Trains self-supervised models on the same web data as CLIP and matches it on visual question answering.

<details>
<summary>Details</summary>

Web-SSL controls for training data by using the same MetaCLIP image pool for visual SSL and CLIP. Pretraining from images alone remains competitive on VQA and keeps improving up to the tested 7B scale.

Web-SSL removes a common confound by comparing pretraining from images alone with language supervision on the same image distribution. The authors vary both how many images the model sees and how large the visual backbone is, then connect learned features to language models for visual QA. This tests whether captions are the decisive source of multimodal usefulness. The main evidence comes from runs using the same training data, and the paper reports stronger scaling for the studied visual SSL variants as compute increases.

</details>

#### Test-Time Registers (2025) · [Paper](https://arxiv.org/abs/2506.08010) · [Code](https://github.com/nickjiang2378/test-time-registers) · [Weights](https://huggingface.co/amildravid4292/clip-vitb16-test-time-registers) · [Official](https://avdravid.github.io/test-time-registers/)

Removes feature map artifacts from existing ViTs without retraining.

<details>
<summary>Details</summary>

Test-Time Registers identify neurons associated with patch artifacts associated with large norms and route their activations to an extra token during inference. The authors report cleaner spatial maps and gains on several dense tasks without updating the backbone.

The work first looks for channels that produce unusually large activations in several trained ViTs. At inference, it moves those activations into auxiliary tokens so image patches can keep representing local content. This addresses an important deployment case because adding learned registers during pretraining requires a new model. The paper checks cleaner attention visually and tests whether improvements carry through to downstream predictions. The setup relies on finding the affected neurons in a specific pretrained backbone.

</details>

#### Franca (2025) · [Paper](https://arxiv.org/abs/2507.14137) · [Code](https://github.com/valeoai/Franca) · [Weights](https://github.com/valeoai/Franca#pretrained-models) · [Official](https://valeoai.github.io/posts/cvpr-2026#franca-nested-matryoshka-clustering-for-scalable-visual-representation-learning)

Fully open data, code and weights, with a clustering head built on nested Matryoshka representations.

<details>
<summary>Details</summary>

Franca trains on ImageNet-21K and a ReLAION subset with nested prototype heads at different feature widths. Its experiments connect this hierarchical clustering to cleaner representations and more reproducible evaluations with frozen features.

The clustering projector groups examples at several feature widths, so nested subvectors receive distinct prototype supervision. This makes it possible to learn feature structure at more than one granularity within a single encoder. The experiments also vary the publicly available training data and the resulting checkpoint scale. Franca's open data sources and training code enable comparisons of recipe changes, while downstream evaluations test whether the resulting representations remain useful outside the original clustering setup.

</details>

#### DINOv3 (2025) · [Paper](https://arxiv.org/abs/2508.10104) · [Code](https://github.com/facebookresearch/dinov3) · [Weights (gated)](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) · [Official](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/)

Scales self-supervised training to 7B parameters. Gram anchoring keeps dense features from degrading during long training.

<details>
<summary>Details</summary>

DINOv3 constrains the Gram matrix of patch features against an earlier teacher snapshot during refinement. This retains local structure at large training scale and improves frozen dense transfer on natural and aerial imagery.

As long self-supervised runs improve global recognition, their patch maps can become less coherent. Gram anchoring transfers relative similarities between patches from a reference model during refinement, preserving local structure while the student continues learning. The report then evaluates the resulting family with frozen backbones and small heads for each task. Tests cover dense prediction on natural images and dedicated satellite imagery, showing how the same training approach can support features from different domains.

</details>

#### JEM (2026) · [Paper](https://arxiv.org/abs/2610.10013)

Aligns matching patch features across views, with an objective derived from information theory.

<details>
<summary>Details</summary>

JEM derives losses for matched patches across views from an information-maximization objective. The paper scales the recipe to 7B parameters and reports strong panoptic segmentation with less training data than its DINOv3 comparison.

The model treats multiple views as observations of overlapping scene content and uses known crop geometry to identify corresponding patches. Its objective rewards agreement where views overlap and uses additional terms to preserve informative feature distributions. The paper evaluates fixed representations on global tasks and several dense probes, including panoptic segmentation. That comparison is especially useful for judging whether a training objective focused on local correspondence can also produce competitive global features.

</details>

### Masked and Predictive

#### BEiT (2021) · [Paper](https://arxiv.org/abs/2106.08254) · [Code](https://github.com/microsoft/unilm/tree/master/beit) · [Weights](https://huggingface.co/microsoft/beit-base-patch16-224-pt22k)

Predicts discrete visual tokens for masked patches, in the style of BERT.

<details>
<summary>Details</summary>

BEiT corrupts image patches and trains a ViT to recover discrete codes produced by a separate visual tokenizer. Fine-tuning experiments cover both ImageNet classification and semantic segmentation.

During training, one path splits the image into patches for the ViT, while an external tokenizer supplies discrete visual codes as targets. Corrupted patches must be identified from context, analogous to recovering masked words in language pretraining. The codebook is used to define the pretraining task. The transferable part is the ViT, which can be fine-tuned for classification of entire images or equipped with a dense segmentation head.

</details>

#### MAE (2021) · [Paper](https://arxiv.org/abs/2111.06377) · [Code (archived)](https://github.com/facebookresearch/mae) · [Weights](https://huggingface.co/facebook/vit-mae-base)

Masks 75% of the image and reconstructs the pixels with a light decoder.

<details>
<summary>Details</summary>

MAE sends only visible patches through the encoder, then adds mask tokens in a small decoder for reconstruction. This asymmetric design makes a high mask ratio useful for both learning and training efficiency.

The encoder processes a small visible portion of the image and the decoder reconstructs pixels for masked patches from that context. Sending only the visible patches through the heavy encoder is a central difference from masked schemes that keep a full token sequence. The paper varies the masking ratio and reconstruction target and studies transfer at several ViT sizes. The largest benefits appear when a substantial portion of the image must be inferred.

</details>

#### iBOT (2021) · [Paper](https://arxiv.org/abs/2111.07832) · [Code (archived)](https://github.com/bytedance/ibot) · [Weights](https://github.com/bytedance/ibot#pre-trained-models)

Masked image modeling with self-distillation and a tokenizer learned online.

<details>
<summary>Details</summary>

iBOT uses a moving teacher as an online target generator for masked patch tokens and distills the global class token as well. The paper links these patch targets to useful local features for dense transfer.

The teacher sees clean images, while the student sees patch masks and predicts distributions over learned targets. A global self-distillation term aligns views of the full image, and the masked term makes local parts of the feature grid carry semantic information. The tokenizer therefore evolves with the vision models during pretraining. The authors use patch visualizations together with dense and global transfer tests to examine how that supervision changes what the encoder retains.

</details>

#### SimMIM (2021) · [Paper](https://arxiv.org/abs/2111.09886) · [Code (archived)](https://github.com/microsoft/SimMIM) · [Weights](https://huggingface.co/microsoft/swin-base-simmim-window6-192) · [Official](https://www.microsoft.com/en-us/research/articles/cvpr-2022-highlights-frontier-research-trends-in-computer-vision/#simmim-a-simple-framework-for-masked-image-modeling)

Masked image modeling reduced to raw pixel regression with a simple head.

<details>
<summary>Details</summary>

SimMIM finds that moderately large random masks and a linear head predicting RGB values suffice for strong pretraining. The approach works with a hierarchical Swin backbone as well as standard image transformers.

The authors simplify three coupled choices in masked modeling: the placement and size of masks, the target being reconstructed, and the decoder used to predict it. Random masks with a moderately large patch size produce a meaningful task without a learned tokenizer. A linear RGB regression head keeps the pretraining overhead small. Results on Swin variants and ViTs suggest that these choices can be separated from the specific structure of the backbone.

</details>

#### MaskFeat (2021) · [Paper](https://arxiv.org/abs/2112.09133) · [Code](https://github.com/facebookresearch/SlowFast/tree/main/projects/maskfeat) · [Weights](https://github.com/facebookresearch/SlowFast/tree/main/projects/maskfeat#results--models)

Predicts HOG features of masked regions instead of pixels.

<details>
<summary>Details</summary>

MaskFeat compares several targets for masked video modeling and finds that oriented-gradient histograms offer good accuracy at low cost. The same objective also works on single frames for image pretraining.

MaskFeat predicts the features of a masked region from visible video context. Oriented-gradient histograms emphasize shape and edges and avoid needing a pretrained visual teacher to define targets. The paper compares them with several learned targets and targets based on pixels. Its action recognition and detection experiments test what the features retain about motion and appearance, and the results on individual frames show which parts of the recipe also transfer to image encoders.

</details>

#### data2vec (2022) · [Paper](https://arxiv.org/abs/2202.03555) · [Code (archived)](https://github.com/facebookresearch/fairseq/tree/main/examples/data2vec) · [Weights](https://huggingface.co/facebook/data2vec-vision-base) · [Official](https://ai.meta.com/blog/the-first-high-performance-self-supervised-algorithm-that-works-for-speech-vision-and-text/)

One self-supervised objective for vision, speech and language.

<details>
<summary>Details</summary>

data2vec regresses contextualized hidden states from a teacher that sees the complete input. The student receives a masked input, and the same training idea is tested on image classification, speech recognition, and text understanding.

The teacher builds representations from the complete input, averaging contextualized features from upper layers to form targets. The masked student learns to approximate those targets with less information. Because the supervision arises from latent states, the same learning principle works with image patches, speech frames, or text tokens. The encoders and front ends still differ across the three applications. The paper evaluates each in its own standard experimental setup.

</details>

#### MSN (2022) · [Paper](https://arxiv.org/abs/2204.07141) · [Code (archived)](https://github.com/facebookresearch/msn) · [Weights](https://huggingface.co/facebook/vit-msn-large)

Matches the representation of a masked view to that of the full image. Works well with few labels.

<details>
<summary>Details</summary>

MSN matches a global student embedding from visible patches to a teacher prediction from an unmasked view. Its frozen features perform well when only a small fraction of ImageNet labels are available.

The student can process only the visible patches, which preserves much of the training efficiency of masking. It predicts a global semantic target from the unmasked teacher, using assignment to prototypes to align the views. The masking objective emphasizes recognition cues that remain useful when labels are scarce. The authors test a frozen representation and protocols with few labeled examples, including an ImageNet run with only 5,000 labeled examples for the downstream classifier.

</details>

#### BEiT v2 (2022) · [Paper](https://arxiv.org/abs/2208.06366) · [Code](https://github.com/microsoft/unilm/tree/master/beit2) · [Weights](https://github.com/microsoft/unilm/tree/master/beit2#pretrained-models)

Trains a semantic visual tokenizer as a better target for masked image modeling.

<details>
<summary>Details</summary>

BEiT v2 first distills a visual teacher into discrete semantic codes, then uses those codes as masked prediction targets. Its large model reports 56.7% mIoU when fine-tuned on ADE20K.

The first stage learns a codebook whose entries preserve semantic features from a pretrained teacher. In the second stage, the masked ViT predicts those codebook indices from the visible image. The report also uses a patch aggregation strategy to apply the local supervision to the global representation. Its results with linear probes and fine-tuning help separate improvements in the frozen features from improvements enabled by training on the target task.

</details>

#### EVA (2022) · [Paper](https://arxiv.org/abs/2211.07636) · [Code](https://github.com/baaivision/EVA/tree/master/EVA-01) · [Weights](https://huggingface.co/BAAI/EVA)

A ViT with a billion parameters trained to reconstruct the CLIP features of masked patches.

<details>
<summary>Details</summary>

EVA reconstructs masked image features from a CLIP teacher conditioned on visible patches. The paper also finds that EVA initialization stabilizes large CLIP training and reduces the compute required relative to training from scratch.

EVA's masked objective borrows semantics from an existing image encoder aligned with language while letting a much larger vision transformer learn from collections of unlabeled images. The target features can encode cues that pixel reconstruction alone would have to learn implicitly. The authors fine-tune the resulting model for recognition, detection, and demanding instance segmentation across many categories. A separate experiment reuses EVA weights to initialize CLIP training, showing a second way to exploit the pretrained tower.

</details>

#### I-JEPA (2023) · [Paper](https://arxiv.org/abs/2301.08243) · [Code (archived)](https://github.com/facebookresearch/ijepa) · [Weights](https://huggingface.co/facebook/ijepa_vith14_1k) · [Official](https://ai.meta.com/blog/yann-lecun-ai-model-i-jepa/)

Predicts the representations of missing image blocks rather than their pixels.

<details>
<summary>Details</summary>

I-JEPA asks a predictor to infer teacher embeddings for large target blocks from a spatially distributed context. The masking study finds that broad targets and informative context matter for learning semantic features.

During pretraining, a context encoder sees the visible region and a predictor is given the positions of missing blocks. The target encoder extracts the features the predictor should recover. This setup makes the content of a missing block important without requiring the model to reproduce raw pixel values. The paper compares block designs and tests learned features on counting and depth alongside linear recognition, showing how a semantic objective can still retain spatial information.

</details>

#### EVA-02 (2023) · [Paper](https://arxiv.org/abs/2303.11331) · [Code](https://github.com/baaivision/EVA/tree/master/EVA-02) · [Weights](https://huggingface.co/Yuxin-CV/EVA-02)

An updated transformer design pretrained to reconstruct CLIP features.

<details>
<summary>Details</summary>

EVA-02 scales a plain ViT with updated design choices and uses a strong CLIP teacher for masked supervision. The 304M model reaches 90.0% fine-tuned ImageNet accuracy with publicly accessible training data.

EVA-02 studies how far masked distillation from a strong teacher aligned with language can take a conventional Transformer. Updates to the Transformer block and positional treatment are paired with a recipe using publicly accessible data. The resulting checkpoints range from small models to a large image backbone and can be fine-tuned for visual tasks or reused in CLIP. The reported ImageNet fine-tuning result and the EVA-02-CLIP zero-shot result come from distinct training and evaluation setups.

</details>

#### AIM (2024) · [Paper](https://arxiv.org/abs/2401.08541) · [Code](https://github.com/apple-aiml-research/ml-aim/tree/main/aim-v1) · [Weights](https://huggingface.co/apple/AIM-7B)

Autoregressive pretraining that predicts image patches in order, like a language model.

<details>
<summary>Details</summary>

AIM trains on sequences of pixels grouped into patches, then evaluates the frozen encoder without the prediction head. A 7B model pretrained on two billion images reaches 84.0% on ImageNet.

AIM presents pretraining as next-patch prediction over a sequence of visual inputs. A causal encoder and prediction head learn to model the sequence, and the learned trunk is then reused for evaluation with frozen features. The paper tracks pretraining loss against downstream accuracy and finds a strong relationship across its scaling runs. That is a key practical result because it gives an indicator of progress during training before each checkpoint is tested with a head for the target task.

</details>

#### CAPI (2025) · [Paper](https://arxiv.org/abs/2502.08769) · [Code](https://github.com/facebookresearch/capi) · [Weights](https://github.com/facebookresearch/capi#pretrained-models)

Predicts the cluster assignments of masked patches.

<details>
<summary>Details</summary>

CAPI clusters dense teacher features online and predicts the prototype assignments of hidden patches. A frozen ViT-L reports 83.8% ImageNet linear accuracy and 32.1% ADE20K linear mIoU.

CAPI learns prototypes over teacher patch features and uses the resulting cluster distributions to supervise a student that sees a masked image. Clustering supplies a compact target for the content of the missing patch while keeping the objective focused on latent semantics. The authors compare representations, losses, and architectures and evaluate the resulting patch grid with a linear segmentation head. The ImageNet and ADE20K comparisons give complementary evidence about global and dense transfer.

</details>

#### LeJEPA (2025) · [Paper](https://arxiv.org/abs/2511.08544) · [Code](https://github.com/galilai-group/lejepa)

Develops a theory of JEPAs and a single regularizer, SIGReg, that replaces common training heuristics.

<details>
<summary>Details</summary>

LeJEPA adds a sketched test for isotropic Gaussian embeddings to a latent prediction objective. It trains without a momentum target or stop-gradient and reports 79% ImageNet linear accuracy for ViT-H/14.

LeJEPA constrains the embedding distribution toward an isotropic Gaussian while learning agreement across related inputs. Its sketched regularizer makes the distributional condition cheaper to estimate on batches. The paper argues for this target through a theoretical analysis and evaluates stability across several architectures and hyperparameters. The reported ImageNet result is a linear probe on a frozen model. That setup is useful for separating the objective's ability to learn features from gains due to end-to-end fine-tuning.

</details>

#### Pixio (2025) · [Paper](https://arxiv.org/abs/2512.15715) · [Code](https://github.com/facebookresearch/pixio) · [Weights (gated)](https://huggingface.co/facebook/pixio-vith16)

An updated MAE with a harder pretraining task, trained on 2B web images.

<details>
<summary>Details</summary>

Pixio revisits pixel reconstruction with a harder masking task, larger models, and web images selected by the authors' pipeline. The resulting features are tested in depth estimation, feed-forward 3D reconstruction, segmentation, and robot learning.

Pixio revisits which prediction task, architecture, and data pipeline are needed for a pixel reconstruction objective at large scale. It makes reconstruction from the visible context harder and uses a web collection curated by the authors' pipeline with little manual filtering. The main evidence is downstream. A largely shared encoder works with depth and reconstruction systems as well as segmentation and robot policies. Those are settings where appearance and geometric information can survive reconstruction training even without direct semantic labels.

</details>

#### NEPA (2025) · [Paper](https://arxiv.org/abs/2512.16922) · [Code](https://github.com/SihanXU/nepa) · [Weights](https://huggingface.co/SixAILab/nepa-large-patch14-224) · [Official](https://sihanxu.me/nepa/)

Predicts the next patch embedding with a causal transformer. No pixel reconstruction, discrete tokens or contrastive loss.

<details>
<summary>Details</summary>

NEPA predicts a stop-gradient next-patch embedding from previous patches. Pretraining on ImageNet-1K yields 85.3% top-1 after fine-tuning a ViT-L and also transfers to ADE20K segmentation.

NEPA embeds each patch and uses causal attention to predict the embedding of the next patch from earlier ones. The target branch receives no gradient through the prediction loss. This keeps the reconstruction in the backbone's own feature space and lets the same Transformer learn from unlabeled images. The paper measures transfer after fine-tuning for classification and segmentation, so the headline scores measure downstream adaptability under the tested recipe.

</details>

#### LingBot-Vision (2026) · [Paper](https://arxiv.org/abs/2607.05247) · [Code](https://github.com/robbyant/lingbot-vision) · [Weights](https://huggingface.co/robbyant/lingbot-vision-vit-large) · [Official](https://technology.robbyant.com/lingbot-vision)

Learns image boundaries and uses them as masked targets, aimed at depth estimation and other dense tasks.

<details>
<summary>Details</summary>

LingBot-Vision learns a dense boundary representation and uses tokens that encode boundaries as masked targets. The approach emphasizes sub-pixel spatial structure, and the paper benchmarks it against DINOv3 on dense prediction.

At scale, useful spatial boundaries include more than obvious edges. The model learns where local structure changes and uses that representation to decide what the student should predict under masking. This encourages the feature grid to retain depth discontinuities and boundaries useful to dense heads. The report compares the resulting backbone with DINOv3 across several downstream tasks. The relevant evidence is the behavior of the patch features under dense evaluation, distinct from the appearance of a standalone boundary map.

</details>

## Multi-Teacher Encoders

Encoders distilled from several pretrained models, such as CLIP, DINOv2 and SAM.

#### SAM-CLIP (2023) · [Paper](https://arxiv.org/abs/2310.15308)

Merges SAM and CLIP into a single backbone.

<details>
<summary>Details</summary>

SAM-CLIP combines multi-task distillation with rehearsal to preserve both teachers' capabilities. The merged backbone uses CLIP semantics with SAM's spatial features for zero-shot semantic segmentation.

The shared backbone learns to imitate the teacher behaviors through separate outputs for each task and rehearses examples related to the teachers' original capabilities. This reduces the amount of data needed compared with full joint training from scratch. A spatial representation can then support segmentation while language information provides category semantics. The paper tests both inherited capabilities and open-vocabulary segmentation, including Pascal VOC and COCO-Stuff. This setting illustrates why complementary teachers can be more useful than several teachers with the same objective.

</details>

#### AM-RADIO (2023) · [Paper](https://arxiv.org/abs/2312.06709) · [Code](https://github.com/NVlabs/RADIO) · [Weights](https://huggingface.co/nvidia/RADIO)

Distills CLIP, DINOv2 and SAM into one model.

<details>
<summary>Details</summary>

AM-RADIO projects one student's outputs toward global and spatial features from each teacher. Its architecture sweep produces E-RADIO, a model suited to efficient inference reported to run at least seven times faster than the teacher models in the paper.

The student uses several output projections to match the different feature formats of CLIP, DINOv2, and SAM. By keeping the common trunk, downstream systems can request features for each task without running each teacher separately. The paper compares architectures under the same distillation recipe and measures inference speed as well as transfer quality. Retrieval, segmentation, and dense correspondence benefit from different teachers, which gives a clearer picture of whether distillation preserved each capability.

</details>

#### Theia (2024) · [Paper](https://arxiv.org/abs/2407.20179) · [Code](https://github.com/rai-opensource/theia) · [Weights](https://huggingface.co/theaiinstitute/theia-base-patch16-224-cdiv) · [Official](https://theia.theaiinstitute.com/)

Distills several vision models into a compact encoder for robot learning.

<details>
<summary>Details</summary>

Theia preserves spatial representations while distilling multiple foundation models into smaller robot encoders. The study also examines whether the distribution of feature norms predicts downstream policy performance.

The evaluation targets manipulation policies that depend on spatial details such as the placement of a gripper or an object. The student learns from several frozen teachers and retains a patch representation for downstream control. The authors compare student and teacher backbones at different model and data budgets. They also study feature norm entropy as an indicator of policy usefulness. That relationship is presented as an empirical observation, with policy success remaining the direct evaluation.

</details>

#### UNIC (2024) · [Paper](https://arxiv.org/abs/2408.05088) · [Code](https://github.com/naver/unic) · [Weights](https://github.com/naver/unic#pretrained-models) · [Official](https://europe.naverlabs.com/research/a-universal-encoder-for-computer-vision/)

Multi-teacher distillation for classification, with teacher dropping to balance each teacher's influence.

<details>
<summary>Details</summary>

UNIC applies teacher losses through projectors attached at several depths and drops some teacher targets during training. The projectors are expendable once the student backbone has been trained.

The teacher projections attach at different depths, so supervision reaches intermediate features as well as the final representation. Randomly dropping a teacher target changes which teacher dominates individual updates and reduces the chance that the student neglects a skill. The paper analyzes how these design choices affect features across tasks. After training, the projection ladder can be discarded, allowing users to evaluate a single student at roughly the capacity of an individual teacher.

</details>

#### RADIOv2.5 (2024) · [Paper](https://arxiv.org/abs/2412.07679) · [Code](https://github.com/NVlabs/RADIO) · [Weights](https://huggingface.co/nvidia/RADIO-H) · [Official](https://github.com/NVlabs/RADIO/blob/main/RADIOv2.5_tech_report.md)

Fixes feature shifts between resolutions and balances the teacher losses.

<details>
<summary>Details</summary>

RADIOv2.5 trains across resolutions with mosaic augmentation and balances target losses for teachers with different activation scales. Its token-compression option retains fine detail while limiting the tokens passed to a language model.

Teachers can differ in their native input resolution and in how much feature magnitudes vary. RADIOv2.5 exposes the student to several resolutions and uses mosaics and better normalization of teacher losses to reduce those mismatches. In multimodal deployments, a compressed token grid gives the language model a bounded input budget. The report evaluates classification, dense tasks, and VLM use, so the resolution improvements can be checked independently of overall accuracy.

</details>

#### DUNE (2025) · [Paper](https://arxiv.org/abs/2503.14405) · [Code](https://github.com/naver/dune) · [Weights](https://github.com/naver/dune#pre-trained-models) · [Official](https://europe.naverlabs.com/research/publications/dune/)

Distills one encoder from both 2D and 3D teachers.

<details>
<summary>Details</summary>

DUNE tests how one student can learn from teachers with different objectives and data distributions. It evaluates shared data and encoding tailored to each teacher on 2D vision, 3D vision, and human perception tasks.

The paper asks how to combine teachers that are specialized for different domains, including generic image features and outputs for geometry or human perception. It varies which inputs teachers share and how their targets are projected into the student. Evaluations compare one backbone with its teachers on each teacher's own tasks. This setup distinguishes successful retention of specialist capabilities from a gain that is visible only on generic image classification.

</details>

#### SigLino (2025) · [Paper](https://arxiv.org/abs/2512.20157) · [Code](https://github.com/tiiuae/siglino) · [Weights](https://huggingface.co/tiiuae/siglino-0.6B) · [Official](https://sofianchay.github.io/amoe/)

Distills SigLIP 2 and DINOv3 together into dense and mixture-of-experts students.

<details>
<summary>Details</summary>

SigLino studies data selection and relational distillation for joining SigLIP 2 semantics with DINOv3 spatial features. Its mixture-of-experts variant also initializes a grounding model with fusion in early layers.

SigLino studies which data examples and supervision schemes give useful transfers from a teacher aligned with language and a self-supervised teacher at the same time. The authors curate OpenLVD200M, apply relational targets, and balance batches by token count. Dense students offer straightforward reuse, while experts let the model increase capacity with bounded active compute. The early-fusion grounding experiment tests whether the same visual weights can initialize a different multimodal architecture.

</details>

#### C-RADIOv4 (2026) · [Paper](https://arxiv.org/abs/2601.17237) · [Code](https://github.com/NVlabs/RADIO) · [Weights](https://huggingface.co/nvidia/C-RADIOv4-H)

Distilled from SigLIP 2, DINOv3 and SAM 3, with better support for a range of resolutions.

<details>
<summary>Details</summary>

C-RADIOv4 updates the three teachers and releases SO400M and H students at similar compute to earlier RADIO models. A ViTDet inference option reduces the cost of processing images at high resolution.

The updated targets bring together SigLIP 2 language semantics, DINOv3 dense features, and SAM 3 segmentation cues. Students are trained to cover changing resolutions and can use the ViTDet path when large images would make full attention expensive. The report compares two model sizes with earlier RADIO checkpoints and their teachers. The intended use is a common visual feature source for multiple heads, including workloads sensitive to fine detail in the patch grid.

</details>

#### EUPE (2026) · [Paper](https://arxiv.org/abs/2603.22387) · [Code](https://github.com/facebookresearch/EUPE) · [Weights](https://huggingface.co/facebook/EUPE-ViT-B)

Distills several expert encoders into a large proxy teacher, then into one small encoder.

<details>
<summary>Details</summary>

EUPE first aggregates diverse experts into a large proxy model, then distills it into a compact student. The authors find that distillation in two stages improves transfer with a small backbone on both image understanding and vision-language tasks.

The proxy is first trained to combine features from larger expert backbones. It then provides a unified target for a small student. This gives the initial aggregation step enough capacity to organize conflicting teacher signals before the transfer must fit a tight inference budget. Across multiple tasks, the authors compare this approach with direct distillation from several teachers and with similarly sized specialists. The gains are relevant when one edge encoder must serve visual recognition, dense features, and multimodal interfaces.

</details>

## Backbone Architectures

Architectures that vision encoders are built on.

#### AlexNet (2012) · [Paper](https://proceedings.neurips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html) · [Code](https://github.com/pytorch/vision/blob/main/torchvision/models/alexnet.py) · [Weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.alexnet.html)

An early convolutional network that demonstrated the value of learning image features at scale on ImageNet.

<details>
<summary>Details</summary>

The original network uses five convolutional layers and three fully connected layers, with ReLU activations and dropout. Its competition submission achieved 15.3% top-5 test error on ILSVRC 2012. The [original training code](https://github.com/computerhistory/AlexNet-Source-Code) is preserved by the Computer History Museum.

The linked torchvision implementation and weights provide a reproducible variant. For spatial features, use the output of `model.features`. For a single image vector, apply the model's pooling and take the penultimate classifier activation in evaluation mode.

</details>

#### VGG (2014) · [Paper](https://arxiv.org/abs/1409.1556) · [Code](https://gist.github.com/ksimonyan/211839e770f7b538e2d8#file-vgg_ilsvrc_16_layers_deploy-prototxt) · [Weights](https://gist.github.com/ksimonyan/211839e770f7b538e2d8#file-readme-md) · [Official](https://www.robots.ox.ac.uk/~vgg/research/very_deep/)

Stacks small 3×3 convolutions to build deep networks whose features transfer beyond ImageNet.

<details>
<summary>Details</summary>

Two successive 3×3 convolutions cover the same area as a single 5×5 convolution and introduce an extra nonlinearity. VGG repeats this pattern in blocks separated by max pooling. The outputs before each pooling step provide feature maps at different spatial resolutions. The linked Caffe definition and weights correspond to VGG-16, called configuration D in the paper.

For image classification on other datasets, the authors froze the network and pooled activations from the penultimate layer into a vector with 4,096 components. A linear SVM trained on features from several image scales reached 89.3% mean average precision on PASCAL VOC 2007. Combining VGG-16 and VGG-19 features raised that figure to 89.7%.

</details>

#### ResNet (2015) · [Paper](https://arxiv.org/abs/1512.03385) · [Code](https://github.com/KaimingHe/deep-residual-networks) · [Weights](https://huggingface.co/microsoft/resnet-50) · [Official](https://people.csail.mit.edu/kaiming/icml16tutorial/index.html)

Residual connections that made very deep networks trainable.

<details>
<summary>Details</summary>

A residual block adds the output of a few learned layers to a shortcut from its input. When the dimensions match, the shortcut can carry the input unchanged. The authors use this design to train networks up to 152 layers deep and transfer the resulting feature maps to object detection on COCO.

On ImageNet, the plain network with 34 layers had higher training error than its counterpart with 18 layers. Residual connections reversed that trend. The linked ResNet-50 weights use v1.5. In bottleneck blocks that reduce the spatial resolution, this variant moves the stride from the first 1×1 convolution to the 3×3 convolution.

</details>

#### DenseNet (2016) · [Paper](https://arxiv.org/abs/1608.06993) · [Code](https://github.com/liuzhuang13/DenseNet) · [Weights](https://huggingface.co/timm/densenet121.tv_in1k) · [Official](https://news.cornell.edu/stories/2017/08/mark-zuckerberg-gives-cis-research-paper-shoutout)

Connects every layer in a block to all the layers after it.

<details>
<summary>Details</summary>

DenseNet concatenates earlier feature maps within a block so later layers can reuse them directly. Narrow growth rates keep the parameter count low, and transition layers downsample between blocks.

Within a dense block, each layer receives a concatenation of previous feature maps. Reuse allows individual layers to add only a small number of new channels, with transition layers between blocks managing resolution and channel count. The design also creates short paths for gradients and earlier features. The authors compare networks at several depths and parameter budgets across small image benchmarks and ImageNet, establishing the benefits and cost of retaining those feature maps.

</details>

#### BiT (2019) · [Paper](https://arxiv.org/abs/1912.11370) · [Code (archived)](https://github.com/google-research/big_transfer) · [Weights](https://huggingface.co/google/bit-50) · [Official](https://research.google/blog/open-sourcing-bit-exploring-large-scale-pre-training-for-computer-vision/)

Large ResNets with group normalization and weight standardization, pretrained for transfer to small datasets.

<details>
<summary>Details</summary>

BiT scales supervised ResNet pretraining and adapts the resulting backbone with a simple fine-tuning recipe. The largest setup reports gains on VTAB and on tasks with few labeled examples.

The recipe first scales supervised pretraining on large image classification collections, then adapts the backbone with a simple downstream rule. Group normalization removes dependence on batch statistics, and weight standardization supports stable transfer at scale. The experiments cover tasks with widely different numbers of labels, including the VTAB benchmark. The paper uses those results to study the interaction between upstream dataset size, backbone capacity, and downstream sample efficiency.

</details>

#### ViT (2020) · [Paper](https://arxiv.org/abs/2010.11929) · [Code](https://github.com/google-research/vision_transformer/blob/main/vit_jax/models_vit.py) · [Weights](https://huggingface.co/google/vit-base-patch16-224) · [Official](https://research.google/blog/transformers-for-image-recognition-at-scale/)

Splits an image into patches and processes them with a standard transformer.

<details>
<summary>Details</summary>

ViT projects image patches of a fixed size to tokens and adds positional embeddings before applying standard self-attention. Pretraining at scale makes the resulting backbone competitive with convolutional models across transfer datasets.

The input projection groups nearby pixels into a sequence that can be processed with conventional Transformer blocks. A learned class token supplies a global output, while the remaining tokens retain information about individual patches. The study varies both data size and architecture, showing why larger pretraining sets are important for a model with relatively few assumptions about image structure. Downstream fine-tuning experiments compare the approach with large convolutional baselines at different compute budgets.

</details>

#### DeiT (2020) · [Paper](https://arxiv.org/abs/2012.12877) · [Code (archived)](https://github.com/facebookresearch/deit) · [Weights](https://huggingface.co/facebook/deit-base-distilled-patch16-224) · [Official](https://ai.meta.com/blog/data-efficient-image-transformers-a-promising-new-technique-for-image-classification/)

Trains ViTs on ImageNet alone with the help of a distillation token.

<details>
<summary>Details</summary>

DeiT trains ViTs with a tuned augmentation and regularization recipe on ImageNet. Its extra distillation token learns a convolutional teacher's predictions through attention and can be combined with the class token at inference.

The training recipe uses strong augmentation and regularization so the backbone can learn on ImageNet alone. A dedicated distillation token attends to image tokens and receives a hard target from a teacher, while the class token learns from the image label. The paper finds convolutional teachers useful in this setting and studies the impact of choosing stronger teachers. The resulting model is a practical supervised baseline when image pretraining on large web datasets is unavailable.

</details>

#### PVT (2021) · [Paper](https://arxiv.org/abs/2102.12122) · [Code](https://github.com/whai362/PVT/blob/v2/classification/pvt.py) · [Weights](https://github.com/whai362/PVT/tree/v2/classification#model-zoo)

A pyramid transformer without convolutions for detection and segmentation.

<details>
<summary>Details</summary>

PVT progressively reduces token resolution and shrinks keys and values inside attention. Its multiscale feature maps can replace a CNN pyramid in detection and segmentation systems.

A dense prediction head needs fine spatial features at several scales. PVT keeps more patches early, then gradually reduces the spatial grid as the number of channels rises. Spatial-reduction attention lowers the number of key and value tokens and limits the cost of these earlier stages. Detectors and segmentation models can consume the pyramid where they would normally use a CNN. The paper compares this substitution across several standard dense tasks.

</details>

#### Swin Transformer (2021) · [Paper](https://arxiv.org/abs/2103.14030) · [Code (archived)](https://github.com/microsoft/Swin-Transformer/blob/main/models/swin_transformer.py) · [Weights](https://huggingface.co/microsoft/swin-large-patch4-window7-224) · [Official](https://www.microsoft.com/en-us/research/articles/five-reasons-to-embrace-transformer-in-computer-vision/)

A hierarchical transformer with attention in shifted local windows.

<details>
<summary>Details</summary>

Swin alternates regular and shifted partitions so information moves between neighboring windows as depth increases. Patch merging builds a multiscale pyramid, and windowed attention keeps cost linear in image area.

At each stage, attention operates within local windows. The next block shifts the window partition, allowing previously separated regions to exchange information. Patch merging then produces coarser feature maps for later stages. This design keeps attention cost controlled at high resolution and exposes features for multiscale detection and segmentation heads. The paper measures those gains alongside classification, which tests the usefulness of the hierarchy outside of the task it was pretrained for.

</details>

#### MLP-Mixer (2021) · [Paper](https://arxiv.org/abs/2105.01601) · [Code](https://github.com/google-research/vision_transformer/blob/main/vit_jax/models_mixer.py) · [Weights](https://huggingface.co/timm/mixer_b16_224.goog_in21k_ft_in1k)

Alternates two MLPs to exchange information across patches and across channels without using attention.

<details>
<summary>Details</summary>

Mixer represents an image as a table with one row per patch and one column per feature channel. The first MLP operates on each column, sharing its weights across channels. The second operates on each row, sharing its weights across patches. Averaging the rows yields a global image vector. The first MLP expects a fixed number of patches, which complicates reuse at a different resolution.

After pretraining on ImageNet-21K and fine-tuning at 224 pixels, Mixer-B/16 reached 80.64% accuracy on ImageNet compared with 84.59% for ViT-B/16. Mixer processed more images per second in the authors' TPU benchmark. The linked timm checkpoint uses the authors' pretrained and fine-tuned weights.

</details>

#### CoAtNet (2021) · [Paper](https://arxiv.org/abs/2106.04803) · [Official](https://research.google/blog/toward-fast-and-accurate-neural-networks-for-image-recognition/)

Stacks convolution and attention stages in one network.

<details>
<summary>Details</summary>

CoAtNet combines depthwise convolution and relative attention in progressively downsampled stages. The experiments vary the size of the pretraining dataset to measure how the hybrid architecture trades inductive bias against capacity.

CoAtNet asks how to combine the data efficiency of convolution with the capacity of attention. Relative attention provides a common view of spatial mixing, and the architecture uses convolution at earlier stages before switching to attention with a wider context. The paper tests several stage placements and scales the amount of pretraining data. Its results address two deployment questions separately: what works with a modest supervised corpus, and how the same architecture behaves when far more data is available.

</details>

#### AugReg (2021) · [Paper](https://arxiv.org/abs/2106.10270) · [Code](https://github.com/google-research/vision_transformer/blob/main/vit_jax_augreg.ipynb) · [Weights](https://github.com/google-research/vision_transformer#available-vit-models)

Studies how data size, augmentation and regularization trade off when training ViTs.

<details>
<summary>Details</summary>

AugReg jointly sweeps data, model size, regularization, and compute for ViTs. With sufficient training and augmentation, public ImageNet-21K runs match or beat checkpoints trained on the much larger private JFT dataset.

The study treats augmentation and regularization as part of the scaling budget. Models are trained with varying amounts of data, compute, and perturbation, then evaluated on downstream transfer. The finding is conditional: stronger augmentation and longer runs can make a smaller public dataset competitive under the tested settings. For practitioners, the comparisons and released checkpoints help distinguish gains from a changed ViT architecture from gains attributable to a tuned training procedure.

</details>

#### Swin V2 (2021) · [Paper](https://arxiv.org/abs/2111.09883) · [Code (archived)](https://github.com/microsoft/Swin-Transformer/blob/main/models/swin_transformer_v2.py) · [Weights](https://huggingface.co/microsoft/swinv2-tiny-patch4-window16-256) · [Official](https://www.microsoft.com/en-us/research/blog/swin-transformer-supports-3-billion-parameter-vision-models-that-can-train-with-higher-resolution-images-for-greater-task-applicability/)

Scales Swin to 3B parameters and images up to 1,536 pixels on each side.

<details>
<summary>Details</summary>

Swin V2 uses post-normalization and scaled cosine attention to stabilize large models. Continuous relative position bias helps transfer weights between window sizes when the resolution increases for fine-tuning.

The original shifted-window hierarchy is retained, but its attention and normalization are redesigned for much greater capacity. Cosine attention limits the effect of very large query and key magnitudes, and the continuous function for positional bias can be evaluated for a larger window than the original training configuration. The paper also uses self-supervised pretraining to reduce label requirements at scale. Its reported results span classification, segmentation, detection, and video recognition, with adaptation to each task.

</details>

#### ConvNeXt (2022) · [Paper](https://arxiv.org/abs/2201.03545) · [Code (archived)](https://github.com/facebookresearch/ConvNeXt) · [Weights](https://huggingface.co/facebook/convnext-base-224)

A pure convolutional network modernized with design choices from ViTs.

<details>
<summary>Details</summary>

ConvNeXt modernizes ResNet step by step with larger depthwise kernels, revised stage ratios, and LayerNorm. The resulting convolutional backbone is evaluated against Swin on ImageNet, COCO, and ADE20K.

The paper begins with a ResNet and changes its training procedure and architecture one component at a time. The resulting network uses downsampling by grouping neighboring pixels, depthwise spatial mixing, and pointwise transformations within a convolutional hierarchy. That design keeps feature maps compatible with standard detection and segmentation systems. The controlled modernization is central to the paper because it shows which apparent advantages of newer Transformer backbones can also be obtained through convolutional design and stronger training settings.

</details>

#### ViTDet (2022) · [Paper](https://arxiv.org/abs/2203.16527) · [Code](https://github.com/facebookresearch/detectron2/tree/main/projects/ViTDet) · [Weights](https://github.com/facebookresearch/detectron2/tree/main/projects/ViTDet#pretrained-models)

Shows that a plain ViT with a single feature scale works well for object detection.

<details>
<summary>Details</summary>

ViTDet builds a feature pyramid by rescaling one ViT feature map and uses mostly local attention with occasional cross-window mixing. A detector using MAE pretraining reaches 61.3 COCO box AP.

ViTDet starts with a conventional ViT checkpoint, typically pretrained with MAE, and makes fine-tuning at high resolution affordable with local windows and a few global propagation blocks. A pyramid is constructed from the final grid by rescaling it, so the backbone need not learn a hierarchy during pretraining. The detector and mask heads then consume familiar multiscale features. The paper's ablations separate the effects of pretraining, window propagation, and the feature pyramid on COCO.

</details>

#### MaxViT (2022) · [Paper](https://arxiv.org/abs/2204.01697) · [Code (archived)](https://github.com/google-research/maxvit) · [Weights](https://github.com/google-research/maxvit#pretrained-maxvit-checkpoints) · [Official](https://research.google/blog/a-multi-axis-approach-for-vision-transformer-and-mlp-models/)

Alternates local block attention with global grid attention.

<details>
<summary>Details</summary>

MaxViT combines MBConv with attention over local blocks and a sparse global grid. Repeating the block gives a hierarchical backbone with global interactions and linear attention complexity in image area.

Block attention exchanges information among nearby pixels, and grid attention connects distant regions on a regular sparse pattern. The two passes fit into a repeatable block with convolution, avoiding dense global attention on every pair of patches. The hierarchical model is evaluated for ImageNet recognition, detection, and visual aesthetics. The authors also use its blocks in a generative model, which tests whether the design works as a general visual operator beyond classification.

</details>

#### DeiT III (2022) · [Paper](https://arxiv.org/abs/2204.07118) · [Code (archived)](https://github.com/facebookresearch/deit/blob/main/models_v2.py) · [Weights](https://github.com/facebookresearch/deit/blob/main/README_revenge.md#model-zoo)

A simpler supervised training recipe that brings plain ViTs level with newer architectures.

<details>
<summary>Details</summary>

DeiT III simplifies augmentation and supervised optimization for plain ViTs and evaluates them at different scales and resolutions. The results provide a stronger supervised baseline for assessing architectural and self-supervised improvements.

DeiT III revisits the baseline before attributing better scores to a new encoder or objective. It tunes supervised training for different data and resolution settings and evaluates larger ViT variants with the same plain architecture. The procedure deliberately builds on a simplified ResNet training recipe. For representation comparisons, its main value is a strong supervised reference. A result over an older ViT training recipe can shrink when the supervised baseline is updated.

</details>

#### InternImage (2022) · [Paper](https://arxiv.org/abs/2211.05778) · [Code](https://github.com/OpenGVLab/InternImage) · [Weights](https://huggingface.co/OpenGVLab/internimage_l_22k_384)

A large convolutional model built on deformable convolutions.

<details>
<summary>Details</summary>

InternImage scales a CNN using deformable operators that learn where to sample. Its largest backbone reports 65.4 COCO detection mAP and 62.9 ADE20K segmentation mIoU under the paper's experimental settings.

Each deformable operator learns offsets and weights for the positions it samples, giving the backbone a receptive field that adapts to the input. InternImage builds a hierarchy from these operators and trains increasingly large variants on larger image collections. The paper reports gains on dense output tasks where sampling a fixed grid can miss useful context. Its smallest and largest configurations serve different compute budgets, and the largest reported COCO score includes the detector and evaluation recipe.

</details>

#### FlexiViT (2022) · [Paper](https://arxiv.org/abs/2212.08013) · [Code](https://github.com/google-research/big_vision/tree/main/big_vision/trainers/proj/flexi) · [Weights](https://github.com/google-research/big_vision/tree/main/big_vision/configs/proj/flexivit#pre-trained-paper-models)

One set of weights that works across many patch sizes.

<details>
<summary>Details</summary>

FlexiViT changes patch size during training and resizes patch embeddings and position parameters to match. A single checkpoint can therefore trade token count for quality at inference and transfer to dense prediction tasks.

Different patch sizes normally change the shape of a ViT's embedding kernel and positional grid. FlexiViT adapts those parameters during training and randomly varies the patch grid the encoder sees. At deployment, larger patches save tokens while smaller patches preserve finer detail. The study compares both options to models trained independently at a fixed patch size across classification, image–text retrieval, and segmentation. The benefit is operational as well as statistical because one checkpoint can cover multiple inference budgets.

</details>

#### ConvNeXt V2 (2023) · [Paper](https://arxiv.org/abs/2301.00808) · [Code (archived)](https://github.com/facebookresearch/ConvNeXt-V2) · [Weights](https://huggingface.co/facebook/convnextv2-base-22k-224)

Redesigns ConvNeXt for masked autoencoder pretraining.

<details>
<summary>Details</summary>

ConvNeXt V2 pairs a fully convolutional masked autoencoder with Global Response Normalization to promote diversity across channels. The authors evaluate models from 3.7M to 650M parameters across classification and dense tasks.

The masked autoencoder must work with a convolutional feature pyramid while avoiding leakage from masked regions. ConvNeXt V2 designs the encoder and masked training setup together so the pretraining objective and the backbone reinforce one another. Global Response Normalization helps control how strongly different channels respond relative to each other. The paper then transfers the backbone to recognition, detection, and segmentation, evaluating how well this recipe works from models sized for mobile devices up to a large backbone.

</details>

#### ViT-22B (2023) · [Paper](https://arxiv.org/abs/2302.05442) · [Official](https://research.google/blog/scaling-vision-transformers-to-22-billion-parameters/)

A recipe for stable training of a ViT with 22 billion parameters.

<details>
<summary>Details</summary>

ViT-22B uses modest architecture and parallelization changes to keep a 22B vision transformer stable and efficient to train. The paper also studies robustness, shape bias, fairness, and transfer with a frozen encoder as scale increases.

ViT-22B shows how scaling becomes an engineering problem as well as an architectural one. Changes to normalization, block computation, and parallel training keep utilization high while reducing instability. The paper benchmarks the trained representation on transfer and examines whether scale changes robustness to distribution shifts and the tendency to rely on shape or texture. These investigations make the model report useful even for users who will only distill or evaluate the released features.

</details>

#### SoViT (2023) · [Paper](https://arxiv.org/abs/2305.13035) · [Code](https://github.com/google-research/big_vision/blob/main/big_vision/models/vit.py)

Uses scaling laws to choose the model shape. SigLIP's So400m comes from here.

<details>
<summary>Details</summary>

SoViT fits scaling laws for depth, width, and other shape choices at a fixed compute budget. Its 400M model approaches much larger ViTs on ImageNet while using less inference compute.

The study fits compute and accuracy surfaces across ViT shape choices. A model with fewer parameters can use the saved compute to see more examples or train longer, and the optimum can differ from simply scaling every dimension up together. SoViT-400m is a concrete architecture obtained using this approach. The authors test transfer to captioning and VQA as well as image recognition, checking that the shape selected for compute efficiency provides useful features beyond the tuning benchmark.

</details>

#### Hiera (2023) · [Paper](https://arxiv.org/abs/2306.00989) · [Code](https://github.com/facebookresearch/hiera) · [Weights](https://huggingface.co/facebook/hiera-base-224-hf)

A hierarchical transformer stripped down to the basics and pretrained with MAE. Used in SAM 2.

<details>
<summary>Details</summary>

Hiera removes several specialized components from a multiscale transformer and recovers spatial inductive bias with masked autoencoder pretraining. Its hierarchy is evaluated on both image and video recognition.

Hiera's hierarchy downsamples tokens in stages, and local mask units make MAE pretraining efficient on the resulting feature layout. The recipe removes many specialized vision components found in earlier multiscale transformers while keeping the multi-resolution outputs that downstream systems need. The experiments compare both training and inference speed on images and video. SAM 2 later uses Hiera as its visual backbone, illustrating how these features can be reused in a separate segmentation model.

</details>

#### NaViT (2023) · [Paper](https://arxiv.org/abs/2307.06304)

Packs images of any resolution and aspect ratio into one training sequence.

<details>
<summary>Details</summary>

NaViT packs patch sequences and masks attention between images in the same batch. It keeps each image's aspect ratio and lets deployment choose a resolution appropriate to the available compute.

Patch n' Pack fits examples with different resolutions into a training sequence of fixed length. An attention mask prevents unrelated images from sharing information, and positional encodings describe the patch locations within each image. This reduces padding and avoids forcing the image into a square. At inference, resolution becomes a continuous way to tune how many tokens the model sees. The paper tests this flexibility in supervised vision as well as contrastive image–text training.

</details>

#### Vision Mamba (2024) · [Paper](https://arxiv.org/abs/2401.09417) · [Code](https://github.com/hustvl/Vim) · [Weights](https://huggingface.co/hustvl/Vim-tiny)

A vision backbone built on bidirectional state space models.

<details>
<summary>Details</summary>

Vision Mamba runs state-space processing in both directions over positional image tokens. Its tests at high resolution report lower memory use and faster feature extraction than the DeiT baseline.

Vim flattens image patches, adds position information, and scans the sequence with forward and backward state-space blocks. Both directions help a patch incorporate context from across the image. The paper tests the design as a classifier and as a backbone for COCO and ADE20K. Feature extraction at high resolution is an important comparison because the longer sequence makes the memory and runtime costs of dense self-attention more visible.

</details>

#### VMamba (2024) · [Paper](https://arxiv.org/abs/2401.10166) · [Code](https://github.com/MzeroMiko/VMamba) · [Weights](https://github.com/MzeroMiko/VMamba#classification-on-imagenet-1k)

A state space backbone that scans the image along four directions.

<details>
<summary>Details</summary>

VMamba's cross-scan traverses a feature map in multiple directions and merges the resulting state-space features. Its hierarchical backbone is tested on classification, object detection, and semantic segmentation.

VMamba converts a grid of spatial features into several ordered sequences, applies selective state-space updates, and merges the results back into a spatial map. Multiple scan directions compensate for the arbitrary ordering of an image under a single raster pass. The backbone progressively changes scale for detection and segmentation outputs. The study varies input size to demonstrate the advantage of the state-space operator for long spatial sequences.

</details>

#### MambaVision (2024) · [Paper](https://arxiv.org/abs/2407.08083) · [Code](https://github.com/NVlabs/MambaVision) · [Weights](https://huggingface.co/nvidia/MambaVision-T-1K)

A hybrid backbone with Mamba blocks first and self-attention in the final layers.

<details>
<summary>Details</summary>

MambaVision redesigns the state-space mixer for visual context and adds self-attention in the later stages. Ablations find that the final attention blocks help capture spatial relationships across distant regions.

The revised mixer processes visual context with a state-space path and an additional non-state-space path, and the later blocks include full self-attention. Earlier stages build a hierarchy for feature extraction while later attention handles relationships across distant regions. The ablation compares different placements of attention and finds it particularly useful near the end of the network. Experiments cover throughput and recognition along with the dense predictions commonly used to evaluate vision backbones.

</details>

#### ViT-5 (2026) · [Paper](https://arxiv.org/abs/2602.08071) · [Code](https://github.com/wangf3014/ViT-5) · [Weights](https://huggingface.co/FengWang3211/ViT-5)

Updates the plain ViT with changes to normalization, activation, position encoding and gating from the past five years.

<details>
<summary>Details</summary>

ViT-5 tests component changes within a plain ViT across understanding and generation. In the authors' SiT diffusion setup, the updated backbone lowers FID from 2.06 to 1.84.

ViT-5 changes normalization, gating, position treatment, and activation functions in an otherwise conventional architecture. The point of studying one component at a time is to make the effect of recent Transformer practices measurable without introducing an entirely new backbone. The authors compare both pretrained visual representations and the use of the blocks in a diffusion model. The reported synthesis gain belongs to the SiT configuration, while understanding tasks provide separate checks for transfer and spatial reasoning.

</details>

#### CanViT (2026) · [Paper](https://arxiv.org/abs/2603.22570) · [Code](https://github.com/m2b3/CanViT) · [Weights](https://huggingface.co/canvit/canvitb16-add-vpe-pretrain-g128px-s512px-in1k-dv3b16-2026-06-22) · [Official](https://m2b3.github.io/CanViT/)

Processes a scene as a series of glimpses and stores them in a shared canvas that covers the whole scene.

<details>
<summary>Details</summary>

CanViT writes sequential glimpses into latent memory indexed by position in the scene so later predictions can use the accumulated spatial context. The paper evaluates frozen features for segmentation even when given only one glimpse at low resolution.

A glimpse produces a local feature grid that is registered to the canvas using its position in the full scene. The canvas retains information from earlier glimpses and is deliberately inexpensive to update, which makes more observations and denser outputs practical. The paper distinguishes the active model's performance on the first view from improvement as additional glimpses arrive. This matters when visual input is acquired progressively and the encoder cannot afford to process the whole scene at uniform detail.

</details>

### Efficient and On-Device

Small or fast encoders for phones, edge devices, and use in real time.

#### MobileNetV2 (2018) · [Paper](https://arxiv.org/abs/1801.04381) · [Code](https://github.com/tensorflow/models/tree/master/research/slim/nets/mobilenet) · [Weights](https://huggingface.co/google/mobilenet_v2_1.0_224) · [Official](https://research.google/blog/mobilenetv2-the-next-generation-of-on-device-computer-vision-networks/)

Inverted residual blocks with linear bottlenecks, designed for low memory use on phones.

<details>
<summary>Details</summary>

MobileNetV2 expands a narrow input, applies a depthwise convolution, and projects back to a narrow output without a nonlinear bottleneck. The paper uses the same blocks for mobile classification, detection, and segmentation.

The narrow input expands through a pointwise convolution, receives spatial filtering via a depthwise convolution, and is projected back linearly. When input and output shapes agree, the residual connection links the narrow representations. This is an inverted arrangement relative to many earlier residual blocks. The paper uses it to improve the trade between mobile accuracy and memory and shows how to pair the backbone with lightweight detection and segmentation components based on DeepLab.

</details>

#### MobileNetV3 (2019) · [Paper](https://arxiv.org/abs/1905.02244) · [Code](https://github.com/tensorflow/models/blob/master/research/slim/nets/mobilenet/mobilenet_v3.py) · [Weights](https://huggingface.co/timm/tf_mobilenetv3_large_100.in1k) · [Official](https://research.google/blog/introducing-the-next-generation-of-on-device-vision-models-mobilenetv3-and-mobilenetedgetpu/)

Combines architecture search with latency measurements on a phone to design small convolutional backbones.

<details>
<summary>Details</summary>

MobileNetV3 starts with the inverted residual blocks of MobileNetV2. A search chooses the block layout, then NetAdapt adjusts the channel counts to meet a latency budget. Some blocks use squeeze-and-excitation to reweight channels. The network also moves an expensive convolution past global pooling, where it processes one vector per image.

The authors evaluate the intermediate feature maps in detectors and segmentation models. On COCO, a detector with MobileNetV3-Large ran over 25% faster than its MobileNetV2 counterpart at similar accuracy. The measurements depend on the device and runtime. The linked checkpoint is a PyTorch conversion of the authors' TensorFlow weights for MobileNetV3-Large.

</details>

#### EfficientNet (2019) · [Paper](https://arxiv.org/abs/1905.11946) · [Code](https://github.com/tensorflow/tpu/tree/master/models/official/efficientnet) · [Weights](https://huggingface.co/google/efficientnet-b0) · [Official](https://research.google/blog/efficientnet-improving-accuracy-and-efficiency-through-automl-and-model-scaling/)

Scales network depth, width and input resolution together.

<details>
<summary>Details</summary>

EfficientNet searches for a compact baseline and scales its depth, width, and image resolution with a shared compound coefficient. The resulting family also transfers to small datasets such as Flowers and CIFAR-100.

EfficientNet searches for an efficient starting CNN, then balances increases in channels, layers, and input resolution as more compute becomes available. The compound rule is tested on models derived from the same baseline and also applied to other convolutional families. The authors measure transfer to smaller image datasets and report model size and inference cost along with accuracy. The B0–B7 family gives concrete examples of how the same rule yields useful checkpoints at several budgets.

</details>

#### EfficientNetV2 (2021) · [Paper](https://arxiv.org/abs/2104.00298) · [Code (archived)](https://github.com/google/automl/tree/master/efficientnetv2) · [Weights](https://huggingface.co/timm/tf_efficientnetv2_s.in21k_ft_in1k) · [Official](https://research.google/blog/toward-fast-and-accurate-neural-networks-for-image-recognition/)

Smaller networks that train faster, found with architecture search and trained on progressively larger images.

<details>
<summary>Details</summary>

EfficientNetV2 selects operators with architecture search that considers training cost. During progressive learning, it increases augmentation and regularization as image resolution grows to preserve accuracy while speeding up early training.

The architecture search includes training speed in its objective and favors some fused operations at earlier stages, where nominally cheap depthwise operations can have poor hardware utilization. During pretraining, input images start smaller and grow as training proceeds. Augmentation strength changes with image size to keep regularization appropriate for smaller inputs. The experiments report both end accuracy and training time, making it easier to see whether the architectural and scheduling changes deliver the intended benefit.

</details>

#### MobileViT (2021) · [Paper](https://arxiv.org/abs/2110.02178) · [Code](https://github.com/apple-aiml-research/ml-cvnets) · [Weights](https://huggingface.co/apple/mobilevit-small)

A lightweight hybrid of convolutions and transformers for mobile devices.

<details>
<summary>Details</summary>

MobileViT uses convolutions to extract local features, unfolds them into patches for transformer mixing, then folds and fuses the result. A model with roughly six million parameters achieves 78.4% ImageNet top-1.

MobileViT blocks encode nearby pixels with convolution, arrange local feature patches as sequences for the transformer, then fold the processed features back into the image grid. This gives the small convolutional pipeline a wider receptive field without turning every early feature map into a full ViT sequence. The paper tests classification and transfer to mobile dense tasks. Its comparison emphasizes model size and accuracy, with runtime still dependent on operator support on the target hardware.

</details>

#### EfficientViT (2022) · [Paper](https://arxiv.org/abs/2205.14756) · [Code](https://github.com/mit-han-lab/efficientvit) · [Weights](https://huggingface.co/han-cai/efficientvit-cls) · [Official](https://hanlab.mit.edu/projects/efficientvit)

Multi-scale linear attention for fast dense prediction at high resolution.

<details>
<summary>Details</summary>

EfficientViT aggregates tokens at several scales before lightweight linear attention. This gives dense predictions both local detail and global context, with latency evaluated across mobile, edge, and server hardware.

The attention module builds tokens at several receptive field sizes and uses a linear formulation to exchange global information cheaply. This enables fine spatial features where conventional softmax attention would dominate the compute budget. The study attaches the encoder to segmentation and promptable segmentation systems and measures end-to-end runtime on several devices. That evaluation is important because fewer arithmetic operations alone do not guarantee lower latency for a dense prediction model.

</details>

#### EfficientFormer (2022) · [Paper](https://arxiv.org/abs/2206.01191) · [Code](https://github.com/snap-research/EfficientFormer) · [Weights](https://huggingface.co/snap-research/efficientformer-l1-300)

A pure transformer designed around latency measured on a phone.

<details>
<summary>Details</summary>

EfficientFormer uses measured mobile latency to guide where to keep feature maps in a layout suitable for convolutions and where to use attention. Its L1 model reports 79.2% ImageNet top-1 at 1.6 ms on iPhone 12 with Core ML.

The authors look at the actual cost of layers and reshaping operations when compiled for mobile hardware. The architecture keeps many early operations in a feature map layout suited to the hardware and reserves attention for stages where the token count is manageable. Model selection uses measured latency on the target phone. The L1 and L7 results therefore represent different points on an accuracy curve for that device, useful for comparing encoders with similar runtime constraints.

</details>

#### TinyViT (2022) · [Paper](https://arxiv.org/abs/2207.10666) · [Code (archived)](https://github.com/microsoft/Cream/tree/main/TinyViT) · [Weights](https://github.com/microsoft/Cream/tree/main/TinyViT#model-zoo)

Small transformers distilled from large models during pretraining.

<details>
<summary>Details</summary>

TinyViT caches sparse teacher predictions to make distillation using large datasets affordable for small transformers. The checkpoint with 21 million parameters reaches 84.8% ImageNet top-1 and is evaluated on downstream transfer.

Instead of running a large teacher every time an image is seen, the distillation pipeline stores compact teacher predictions that can be reused during training. This allows small hierarchical transformers to learn from large upstream image collections with much lower teacher overhead. The paper studies model size, resolution, and downstream transfer. The 21M model's score is for a specific ImageNet evaluation setting, while higher resolution offers another way to spend compute with the same backbone.

</details>

#### ToMe (2022) · [Paper](https://arxiv.org/abs/2210.09461) · [Code (archived)](https://github.com/facebookresearch/ToMe) · [Weights](https://github.com/facebookresearch/ToMe#training-with-mae) · [Official](https://research.facebook.com/blog/2023/2/token-merging-your-vit-but-faster/)

Speeds up existing ViTs by merging similar tokens, without retraining.

<details>
<summary>Details</summary>

ToMe uses lightweight matching to combine redundant tokens as they move through the network. The paper tests pretrained image, audio, and video transformers and measures how throughput affects accuracy.

ToMe splits tokens into groups, cheaply identifies similar pairs, and merges selected pairs so later layers operate on a shorter sequence. Merged tokens retain information about the regions they represent. The approach can work to a frozen model or included in training, where adaptation can close part of the quality gap. The paper evaluates both modes for images, audio, and video, where redundancy can involve neighboring patches or repeated content across frames.

</details>

#### FastViT (2023) · [Paper](https://arxiv.org/abs/2303.14189) · [Code](https://github.com/apple-aiml-research/ml-fastvit) · [Weights](https://github.com/apple-aiml-research/ml-fastvit#fastvit-model-zoo)

A hybrid network that fuses the branches used during training for faster inference.

<details>
<summary>Details</summary>

FastViT folds branches and skip paths into a simple operator for inference, reducing memory access. The paper measures latency on a phone and a desktop GPU and evaluates transfer to dense tasks.

The RepMixer uses branches during training that can be combined algebraically into a simple inference operator. This limits activation traffic and simplifies the inference graph, which matters on phones as much as the nominal FLOP count. The paper examines several downstream uses, including detection and segmentation, and tests responses to corruptions. Its latency comparisons use both a mobile device and a desktop accelerator to show where the architecture delivers practical speed.

</details>

#### RepViT (2023) · [Paper](https://arxiv.org/abs/2307.09283) · [Code](https://github.com/THU-MIG/RepViT) · [Weights](https://github.com/THU-MIG/RepViT#models)

A mobile CNN that borrows design choices from lightweight ViTs.

<details>
<summary>Details</summary>

RepViT separates token mixing from channel mixing in a lightweight CNN and reparameterizes its blocks at deployment. The authors report more than 80% ImageNet top-1 at 1 ms on an iPhone 12.

The design keeps convolutional operators while borrowing the separation between spatial token mixing and channel mixing seen in efficient Transformers. The branches used during training are fused to reduce runtime overhead. The paper also replaces the encoder in a promptable segmentation system, demonstrating a use beyond ImageNet. The iPhone results depend on the tested compilation and input setting, so the useful comparison is to other compiled mobile backbones at a matched operating point.

</details>

#### TinyCLIP (2023) · [Paper](https://arxiv.org/abs/2309.12314) · [Code (archived)](https://github.com/microsoft/Cream/tree/main/TinyCLIP) · [Weights](https://huggingface.co/wkcn/TinyCLIP-ViT-39M-16-Text-19M-YFCC15M)

Compresses CLIP by inheriting part of its weights and imitating its image-text similarity scores.

<details>
<summary>Details</summary>

TinyCLIP initializes smaller towers from selected teacher weights and trains them to match cross-modal affinity distributions. The paper evaluates compression at several sizes on zero-shot classification and transfer tasks.

Affinity mimicking teaches the student how the teacher ranks a batch of image–caption relationships, including degrees of relevance among positive and negative pairs. Weight inheritance provides a starting approximation to the larger teacher so compression does not begin from random initialization. The authors vary student size and measure how student size affects classification, retrieval, and compute. Their results are useful when only a small image and text tower can be hosted together on a device.

</details>

#### MobileCLIP (2023) · [Paper](https://arxiv.org/abs/2311.17049) · [Code](https://github.com/apple-aiml-research/ml-mobileclip/tree/main/mobileclip) · [Weights](https://huggingface.co/apple/MobileCLIP-S2-OpenCLIP)

CLIP models optimized for low latency trained on a dataset that stores captions and embeddings from larger models.

<details>
<summary>Details</summary>

MobileCLIP stores extra captions and teacher embeddings so small towers can learn from expensive teachers without recomputing their outputs every step. The released family is designed for fast retrieval and classification on a device.

The dataset records multiple forms of supervision, including synthetic captions and embeddings from a teacher ensemble. This shifts expensive teacher computation to data preparation and allows many mobile models to reuse it. The paper compares hybrid and transformer visual backbones using both quality and runtime. It also applies reinforced training to a standard ViT-B, testing the effect of the data and distillation recipe on a standard architecture.

</details>

#### MobileNetV4 (2024) · [Paper](https://arxiv.org/abs/2404.10518) · [Code](https://github.com/tensorflow/models/blob/master/official/vision/modeling/backbones/mobilenet.py)

Combines a universal inverted bottleneck block with architecture search. Runs fast on phone CPUs, GPUs and accelerators.

<details>
<summary>Details</summary>

MobileNetV4 searches over a common inverted bottleneck that can express several convolutional block designs. It adds mobile multi-query attention and evaluates speed across CPUs, GPUs, DSPs, and accelerators.

The search space places depthwise operations at different points around the inverted bottleneck, allowing the optimizer to find both convolutional and hybrid designs. Mobile multi-query attention lowers overhead by sharing keys and values across query heads. The hardware evaluation compares several mobile compute fabrics because a block that is fast on one accelerator can be slower on another. The release includes multiple model sizes so deployment can choose a target accuracy and latency together.

</details>

#### MobileCLIP2 (2025) · [Paper](https://arxiv.org/abs/2508.20691) · [Code](https://github.com/apple-aiml-research/ml-mobileclip/tree/main/mobileclip2) · [Weights](https://huggingface.co/apple/MobileCLIP2-S0)

Improves MobileCLIP with better teachers and captions.

<details>
<summary>Details</summary>

MobileCLIP2 improves its teacher ensemble with encoders trained on DFN data and captioners fine-tuned on diverse datasets. Ablations show that the temperature for distillation matters and that captions from different generators can complement one another.

The improved data pipeline includes multiple caption generators and better teachers for image and text alignment. Fine-tuning the captioners on a diverse set of examples makes their captions less interchangeable, and tuning the distillation temperature helps the student learn the useful ordering of alternatives. The paper compares checkpoint sizes with both larger CLIP backbones and mobile options with similar latency. These tests make it possible to separate compression benefits from gains due to stronger teacher supervision.

</details>

## Spatial and Video Encoders

### Segmentation, Geometry and Humans

Models that predict masks, depth, 3D structure or human pose.

#### SegFormer (2021) · [Paper](https://arxiv.org/abs/2105.15203) · [Code](https://github.com/NVlabs/SegFormer) · [Weights](https://huggingface.co/nvidia/mit-b2) · [Official](https://developer.nvidia.com/blog/nvidia-research-presenting-20-papers-at-neurips-2021/)

A Mix Transformer encoder produces four feature maps that a small decoder combines for semantic segmentation.

<details>
<summary>Details</summary>

SegFormer embeds overlapping patches and progressively reduces the resolution of the image. The four stages return grids at strides of 4, 8, 16 and 32 pixels. Attention operates on a shorter sequence of keys and values in the early stages. A depthwise convolution inside each feedforward block supplies local spatial information without a fixed table of position embeddings.

The authors tested how much the finer grids contribute by varying the inputs to the same type of decoder. On ADE20K, MiT-B2 scored 43.1 mIoU using only the last stage and 45.4 with all four stages. The linked weights cover the encoder pretrained on ImageNet. Predicting segmentation masks also requires a trained decoder.

</details>

#### CroCo v2 (2022) · [Paper](https://arxiv.org/abs/2211.10408) · [Code](https://github.com/naver/croco) · [Weights](https://github.com/naver/croco#preparation) · [Official](https://europe.naverlabs.com/research/3d-foundation-models/)

Learns 3D structure by completing one view of a scene from another.

<details>
<summary>Details</summary>

CroCo v2 reconstructs masked regions of a target image using a second view of the same scene. Real image pairs and relative position encoding make the learned features useful for stereo and optical flow.

Training masks the target image and lets the decoder use the visible target patches together with an unmasked view of the same scene. The missing appearance can be inferred by finding corresponding structures in the other view. CroCo v2 improves the variety of training pairs and the position handling of the Transformer. It then fine-tunes for stereo and optical flow, testing whether cross-view completion provides the geometric features needed without a handcrafted matching pipeline.

</details>

#### SAM (2023) · [Paper](https://arxiv.org/abs/2304.02643) · [Code](https://github.com/facebookresearch/segment-anything) · [Weights](https://huggingface.co/facebook/sam-vit-huge) · [Official](https://ai.meta.com/blog/segment-anything-foundation-model-image-segmentation/)

Promptable segmentation with a heavy image encoder that runs once per image.

<details>
<summary>Details</summary>

SAM caches an image embedding, then uses a small decoder to produce masks from points, boxes, or prior masks. Its interactive data engine collected over a billion masks on about 11 million images.

The image encoder is the expensive shared stage. A separate prompt encoder describes what the user has selected, and a light mask decoder combines both inputs to return one or more candidate masks. Ambiguous clicks can therefore produce several plausible segmentations. SAM's data engine alternates between model predictions and human input to grow the mask dataset. The paper evaluates zero-shot transfer and studies how well the prompt interface adapts to different segmentation tasks.

</details>

#### MobileSAM (2023) · [Paper](https://arxiv.org/abs/2306.14289) · [Code](https://github.com/ChaoningZhang/MobileSAM) · [Weights](https://github.com/ChaoningZhang/MobileSAM/blob/master/weights/mobile_sam.pt)

Distills SAM's image encoder into a small TinyViT that works with the original prompt encoder and mask decoder.

<details>
<summary>Details</summary>

MobileSAM trains a student to reproduce the feature grid that SAM's ViT-H produces for each image. Matching that grid lets the student learn independently of the mask decoder. Once the predictor has processed a photograph, `get_image_embedding()` returns the cached features. A user can try several points or boxes on the same photograph without running TinyViT again.

The paper reports that replacing ViT-H reduced the encoder from 632 million parameters to 5.78 million. Encoding an image took 8 ms for MobileSAM and 452 ms for the original SAM in the authors' GPU test. Those times exclude prompt processing and mask decoding, and actual latency on a phone depends on the device.

</details>

#### DUSt3R (2023) · [Paper](https://arxiv.org/abs/2312.14132) · [Code](https://github.com/naver/dust3r) · [Weights](https://huggingface.co/naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt) · [Official](https://europe.naverlabs.com/blog/3d-reconstruction-models-made-easy/)

Predicts a 3D point for every pixel in a pair of images, without known camera parameters.

<details>
<summary>Details</summary>

DUSt3R regresses dense pointmaps for both views into a shared coordinate frame. For larger collections, a global alignment stage reconciles overlapping pairwise predictions and yields a common reconstruction.

The network predicts where pixels from a pair lie in 3D directly, sidestepping the usual need to estimate calibrated cameras before triangulation. Cross-view attention helps the model link the two images, and a confidence field indicates where its point estimates are reliable. With more views, optimization aligns the pairwise maps to a scene frame. The same outputs can be used for depth, relative pose, and reconstruction, with each downstream task placing different demands on geometric consistency.

</details>

#### Depth Anything (2024) · [Paper](https://arxiv.org/abs/2401.10891) · [Code](https://github.com/LiheYoung/Depth-Anything) · [Weights](https://huggingface.co/LiheYoung/depth_anything_vitl14) · [Official](https://depth-anything.github.io/)

Adapts DINOv2 to monocular depth estimation using depth maps predicted for 62 million unlabeled images.

<details>
<summary>Details</summary>

A teacher trained on labeled images predicts relative depth for a much larger collection of photographs. The student learns from those predictions under strong image augmentation. A second objective keeps its patch features close to those of a frozen DINOv2 encoder, helping preserve information about what each region depicts.

The released model takes patch tokens from the last four transformer blocks and feeds them to a DPT head. Those tokens also transfer to semantic segmentation. After fine-tuning with Mask2Former on ADE20K, the adapted encoder reached 59.4 mIoU compared with 58.8 for the original DINOv2. The linked depth model estimates which surfaces are closer. Distances in meters require separate calibration or training.

</details>

#### Depth Anything V2 (2024) · [Paper](https://arxiv.org/abs/2406.09414) · [Code](https://github.com/DepthAnything/Depth-Anything-V2) · [Weights](https://huggingface.co/depth-anything/Depth-Anything-V2-Small) · [Official](https://depth-anything-v2.github.io/)

Trains a depth estimator built on DINOv2 with synthetic labels and pseudo-labeled real images.

<details>
<summary>Details</summary>

Depth Anything V2 trains a depth teacher on synthetic scenes, then uses its predictions on real images to supervise smaller students. Fine-tuning with metric labels yields checkpoints that estimate absolute distances.

The first stage uses synthetic images because their depth surfaces can be labeled accurately, including edges that noisy real labels blur. A large teacher transfers those predictions to a broad collection of real images, supporting students at several sizes. The released models that predict relative depth measure ordering and scene structure, while separate metric variants are adapted with calibrated labels. The paper also introduces a benchmark with difficult cases drawn from real images to make gains in visual detail easier to assess.

</details>

#### MASt3R (2024) · [Paper](https://arxiv.org/abs/2406.09756) · [Code](https://github.com/naver/mast3r) · [Weights](https://huggingface.co/naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric) · [Official](https://europe.naverlabs.com/blog/mast3r-matching-and-stereo-3d-reconstruction/)

Adds a local feature head to DUSt3R for image matching.

<details>
<summary>Details</summary>

MASt3R learns dense local descriptors alongside the pointmaps from DUSt3R. It uses reciprocal matching to recover correspondences efficiently and reports substantial gains on the Map-free localization benchmark.

The geometry backbone still predicts points, while a second head learns descriptors that can be matched between views. Reciprocal nearest-neighbor matching avoids exhaustive comparison of every pair of fine spatial features. The added representations can provide explicit correspondences even where relying only on predicted geometry is difficult. The paper evaluates image matching and camera localization, including Map-free scenes where the system has very limited reference observations.

</details>

#### SAM 2 (2024) · [Paper](https://arxiv.org/abs/2408.00714) · [Code](https://github.com/facebookresearch/sam2) · [Weights](https://huggingface.co/facebook/sam2-hiera-large) · [Official](https://ai.meta.com/research/sam2/)

Extends promptable segmentation to video with a Hiera encoder and streaming memory.

<details>
<summary>Details</summary>

SAM 2 stores information from earlier frames and prompts in a streaming memory, which guides masks in later frames. The study reports stronger video segmentation accuracy with roughly a third as many user interactions.

For video, prompts can specify an object in one frame and the decoder uses the memory of previous observations to segment it later. The architecture combines a frame encoder, memory attention, and a lightweight mask decoder. The SA-V data engine collects and corrects masks across entire video tracks. The experiments measure both the quality of propagated masks and the number of interventions needed, which is particularly important for interactive annotation.

</details>

#### Sapiens (2024) · [Paper](https://arxiv.org/abs/2408.12569) · [Code](https://github.com/facebookresearch/sapiens) · [Weights](https://huggingface.co/facebook/sapiens-pretrain-1b) · [Official](https://rawalkhirodkar.github.io/sapiens/)

ViTs pretrained on 300M images of people at a resolution of 1024 pixels.

<details>
<summary>Details</summary>

Sapiens uses masked pretraining on a curated collection of human images before specializing for pose, body parts, depth, and surface normals. The study finds benefits from data drawn from the target domain at matched compute.

Sapiens devotes its pretraining budget to detailed photos of people and uses masked reconstruction before training on the target task. Working with detailed images of people helps downstream heads recover small joints, body boundaries, and surface orientation. The paper varies model size and compares pretraining on images of people with pretraining on more general data under a similar compute budget. Its headline improvements are on dedicated human datasets, so those results establish how well the backbone transfers to human perception tasks.

</details>

#### VGGT (2025) · [Paper](https://arxiv.org/abs/2503.11651) · [Code](https://github.com/facebookresearch/vggt) · [Weights](https://huggingface.co/facebook/VGGT-1B) · [Official](https://vgg-t.github.io/)

Predicts camera parameters, depth, 3D points and tracks across views in one forward pass.

<details>
<summary>Details</summary>

VGGT predicts several scene properties jointly from image tokens in a single forward pass. Its pretrained features also improve downstream non-rigid tracking and feed-forward novel-view synthesis in the reported experiments.

VGGT alternates attention that mixes patches within each frame with attention that lets frames exchange information. Task heads read the resulting representation to estimate cameras, depths, point maps, and tracks. Training these predictions jointly encourages a shared model of the scene and gives several ways to use the learned backbone. The paper compares direct predictions with methods that rely on later geometry optimization and separately probes transfer to tracking and view synthesis systems.

</details>

#### Depth Anything 3 (2025) · [Paper](https://arxiv.org/abs/2511.10647) · [Code](https://github.com/ByteDance-Seed/Depth-Anything-3) · [Weights](https://huggingface.co/depth-anything/DA3-BASE) · [Official](https://depth-anything-3.github.io/)

Predicts depth and camera rays from any number of views with a plain transformer. Camera poses are optional.

<details>
<summary>Details</summary>

Depth Anything 3 represents geometry with paired depth and ray predictions to unify single-view and multi-view inputs. Training with a teacher and student preserves fine detail while providing geometrically consistent outputs across views.

Depth Anything 3 treats depth and ray directions as a common representation for multiple input views. This allows a straightforward Transformer to reconcile observations with or without externally supplied poses. The paper studies teacher–student supervision and resolution choices to preserve local depth detail. It evaluates both monocular performance and multi-view geometry, which are distinct tests because a plausible depth map for each image does not guarantee agreement across views.

</details>

#### SAM 3 (2025) · [Paper](https://arxiv.org/abs/2511.16719) · [Code](https://github.com/facebookresearch/sam3) · [Weights (gated)](https://huggingface.co/facebook/sam3) · [Official](https://ai.meta.com/research/sam3/)

Detects, segments and tracks every instance of a concept given as a short phrase or an example image.

<details>
<summary>Details</summary>

SAM 3 extends prompting from a specific object to all instances of a concept. A separate presence head helps the model decide whether the concept exists before it localizes and segments instances.

SAM 3 accepts phrases or exemplar images that identify a category concept, and it can return masks for several matching objects. A presence prediction checks whether the concept applies, while localization and tracking handle where the objects are across frames. The paper introduces promptable concept segmentation and a benchmark for that interface. It also evaluates earlier instance-level prompt behavior so users can judge whether a broader concept interface preserves familiar SAM workflows.

</details>

#### E-RayZer (2025) · [Paper](https://arxiv.org/abs/2512.10950) · [Code](https://github.com/QitaoZhao/E-RayZer) · [Weights](https://huggingface.co/qitaoz/E-RayZer) · [Official](https://qitaozhao.github.io/E-RayZer)

Learns 3D features without labels by predicting cameras and 3D Gaussians and rendering the views back.

<details>
<summary>Details</summary>

E-RayZer learns multi-view geometry by predicting explicit cameras and 3D scene representations that reconstruct the input views. The learned encoder improves pose estimation over its latent view-synthesis predecessor.

The training task reconstructs an explicit 3D scene from multiple images without externally provided geometry labels. Camera estimates and a representation built from 3D Gaussians are used to render views back to image space, making correct geometry valuable for reconstruction. The learned encoder is then tested separately on pose and other 3D tasks. This is evidence for useful spatial features even where obtaining labeled camera and depth data is expensive.

</details>

#### Sapiens2 (2026) · [Paper](https://arxiv.org/abs/2604.21681) · [Code](https://github.com/facebookresearch/sapiens2) · [Weights](https://huggingface.co/facebook/sapiens2-pretrain-1b) · [Official](https://rawalkhirodkar.github.io/sapiens2/)

Scales Sapiens to 1B images and 5B parameters and adds a contrastive objective.

<details>
<summary>Details</summary>

Sapiens2 combines masked reconstruction with contrastive supervision to capture both appearance and semantics. The larger training recipe improves segmentation of body parts and surface normals and extends the model family to pointmaps and albedo.

Sapiens2 expands the corpus of images of people and makes reconstruction and contrastive learning cooperate within one backbone. Reconstruction preserves local appearance, while contrastive supervision ties together broader semantic cues. The larger models are evaluated on established human pose, part segmentation, and normals datasets, plus new output types such as albedo. The extra outputs show how the pretraining recipe transfers to both appearance and geometry without changing the broad application domain.

</details>

### Video Encoders

Encoders that model time as well as space.

#### SlowFast (2018) · [Paper](https://arxiv.org/abs/1812.03982) · [Code](https://github.com/facebookresearch/SlowFast) · [Weights](https://github.com/facebookresearch/SlowFast/blob/main/MODEL_ZOO.md) · [Official](https://ai.meta.com/blog/slowfast-video-recognition-through-dual-frame-rate-analysis/)

A slow pathway for appearance and a lightweight fast pathway for motion.

<details>
<summary>Details</summary>

SlowFast samples frames at two rates and exchanges information through lateral connections. A narrow branch that samples more frames makes motion information affordable, while the branch that samples fewer frames carries detailed appearance.

The slow branch processes relatively few frames with higher channel capacity, preserving visual semantics at a manageable cost. The fast branch samples many more frames with fewer channels, then passes motion information to the slow branch through lateral connections. The authors ablate the two paths and compare the combined network on action classification and detection. This separates the effect of temporal sampling from the effect of adding additional model capacity.

</details>

#### TimeSformer (2021) · [Paper](https://arxiv.org/abs/2102.05095) · [Code (archived)](https://github.com/facebookresearch/TimeSformer) · [Weights](https://huggingface.co/facebook/timesformer-base-finetuned-k400) · [Official](https://ai.meta.com/blog/timesformer-a-new-architecture-for-video-understanding/)

Splits attention into separate temporal and spatial steps.

<details>
<summary>Details</summary>

TimeSformer compares attention patterns for frame tokens and finds divided space–time attention effective. The factorization makes much longer clips feasible and is evaluated on Kinetics action recognition.

TimeSformer extracts a patch sequence per frame, then compares ways to exchange information across space and time. Dividing attention lets each spatial location first gather temporal evidence from other frames, after which patches interact within the frame. The paper considers alternatives such as joint space–time attention and reports accuracy and efficiency on video benchmarks. The architecture is especially useful when a workflow needs to expand clip duration beyond what dense attention can comfortably handle.

</details>

#### ViViT (2021) · [Paper](https://arxiv.org/abs/2103.15691) · [Code](https://github.com/google-research/scenic/tree/main/scenic/projects/vivit) · [Weights](https://huggingface.co/google/vivit-b-16x2-kinetics400)

Compares several ways to factorize a video transformer over space and time.

<details>
<summary>Details</summary>

ViViT compares joint attention, separate spatial and temporal encoders, and other factorized designs. Its experiments show how initialization from image models and regularization help train video transformers on smaller datasets.

ViViT builds visual tokens from sampled frames or short spatiotemporal volumes and then varies the order of spatial and temporal mixing. Some variants summarize the frames before applying temporal attention, while others factorize attention inside each layer. The model comparisons cover datasets that emphasize scenery as well as datasets that emphasize motion. Together with the initialization experiments, they show how to choose a variant under different data budgets and clip lengths.

</details>

#### Video Swin Transformer (2021) · [Paper](https://arxiv.org/abs/2106.13230) · [Code](https://github.com/SwinTransformer/Video-Swin-Transformer) · [Weights](https://github.com/SwinTransformer/Video-Swin-Transformer#kinetics-400)

Extends Swin attention to short blocks of video and shifts the windows across both space and time.

<details>
<summary>Details</summary>

Video Swin groups pixels into blocks that span two frames and a 4×4 patch in each frame. Each attention window covers a small neighborhood of these blocks. Shifting the boundaries in the next layer lets information travel between windows. Later stages merge neighboring patches within each frame, preserving the temporal dimension of the feature grid returned by the backbone.

The authors isolated the effect of shifting windows on Kinetics-400. Swin-T reached 78.1% top-1 accuracy with fixed windows, 78.5% with spatial shifts alone and 78.8% with shifts along all three axes. The comparison uses the same model size and image pretraining throughout.

</details>

#### VideoMAE (2022) · [Paper](https://arxiv.org/abs/2203.12602) · [Code](https://github.com/MCG-NJU/VideoMAE) · [Weights](https://huggingface.co/MCG-NJU/videomae-base)

Masked autoencoding for video with 90 to 95% of the input masked.

<details>
<summary>Details</summary>

VideoMAE masks the same spatial positions across frames to limit easy copying between adjacent frames. With very high masking, a vanilla ViT learns transferable video features even without extra pretraining data.

The masking pattern hides a spatial patch across many frames so the decoder cannot trivially copy missing content from a neighboring frame. The encoder handles only the tiny visible subset and the decoder predicts the pixels of masked tube regions. This allows efficient training even with a high mask ratio. The paper also compares how well pretraining data match the downstream domain, finding that transfer depends on more than the total amount of unlabeled video.

</details>

#### OmniMAE (2022) · [Paper](https://arxiv.org/abs/2206.08356) · [Code (archived)](https://github.com/facebookresearch/omnivore/tree/main/omnimae) · [Weights](https://github.com/facebookresearch/omnivore/tree/main/omnimae#model-zoo)

Uses one masked autoencoder to pretrain a shared vision transformer on images and videos.

<details>
<summary>Details</summary>

OmniMAE runs both images and clips through the same encoder. It embeds them as spatiotemporal tokens, treating an image as a short clip, and trains a decoder to reconstruct heavily masked inputs. For downstream features, use the encoder with visible inputs and take its token activations.

The model zoo lists weights from joint pretraining separately from checkpoints adapted to individual tasks. The paper's ViT-H reports 86.6% top-1 on ImageNet and 75.5% on Something-Something V2 after fine-tuning for each task.

</details>

#### X-CLIP (2022) · [Paper](https://arxiv.org/abs/2208.02816) · [Code (archived)](https://github.com/microsoft/VideoX/tree/master/X-CLIP) · [Weights](https://huggingface.co/microsoft/xclip-base-patch16-zero-shot)

Extends CLIP to action recognition with cross-frame attention and prompts conditioned on the video.

<details>
<summary>Details</summary>

This X-CLIP adapts a CLIP model trained on images to action classification using cross-frame communication and prompts conditioned on the video. The authors evaluate this adaptation in both zero-shot and few-shot protocols.

The method inserts cross-frame attention into the visual pathway so frames can communicate before producing a global feature for the video. A prompting component adjusts text representations to the video content and class labels. Starting from pretrained CLIP gives the system a strong appearance model. The authors compare zero-shot, few-shot, and fully supervised action recognition, which tests when temporal adaptation is beneficial and how much new labeled video it needs.

</details>

#### InternVideo (2022) · [Paper](https://arxiv.org/abs/2212.03191) · [Code](https://github.com/OpenGVLab/InternVideo/tree/main/InternVideo1) · [Weights](https://huggingface.co/OpenGVLab/InternVideo1.0) · [Official](https://internvideo.github.io/)

Combines masked video pretraining with contrastive learning on paired videos and text to learn transferable video features.

<details>
<summary>Details</summary>

The masked branch learns temporal and spatial structure by reconstructing video, while the contrastive branch aligns clips with language. The paper combines features from both branches and evaluates them across action recognition, retrieval and temporal localization.

Use the masked video encoder for spatiotemporal features or the contrastive video tower for retrieval vectors in a space shared by video and text. The model zoo lists the pretrained InternVideo-MM-L-14 contrastive checkpoint and links the masked video checkpoints separately.

</details>

#### VideoMAE V2 (2023) · [Paper](https://arxiv.org/abs/2303.16727) · [Code](https://github.com/OpenGVLab/VideoMAEv2) · [Weights](https://huggingface.co/OpenGVLab/VideoMAEv2-giant)

Scales VideoMAE to a billion parameters by masking the decoder input as well.

<details>
<summary>Details</summary>

VideoMAE V2 gives both the encoder and decoder only subsets of spatiotemporal tokens during pretraining. The lower reconstruction cost makes a video ViT with a billion parameters practical and transfers to several recognition benchmarks.

The encoder mask reduces how many tokens go into the heavy ViT, and a second selection restricts the decoder workload during reconstruction. This is important because video sequences retain a very large masked portion even when only a few tokens are visible. The study also explores data scaling and progressive training. The reported recognition results demonstrate the transferred features after adaptation and are provided for several action datasets with different temporal requirements.

</details>

#### VideoPrism (2024) · [Paper](https://arxiv.org/abs/2402.13217) · [Code](https://github.com/google-deepmind/videoprism) · [Weights](https://huggingface.co/google/videoprism-base-f16r288) · [Official](https://research.google/blog/videoprism-a-foundational-visual-encoder-for-video-understanding/)

A general video encoder pretrained on 36M captioned videos and 582M clips with noisy text.

<details>
<summary>Details</summary>

VideoPrism first learns semantic video representations with text and then distills global and local features through masked video modeling. The paper tests a frozen encoder on action understanding, retrieval, and scientific footage.

The first stage aligns clips and text to teach the model what a clip depicts. A second stage learns to predict contextualized clip representations from masked video tokens, combining local and global targets and a token shuffling scheme. This exposes the encoder to motion evidence that a brief caption for the entire clip can omit. The paper uses one frozen backbone across 33 evaluations, including video classification, retrieval, question answering, and scientific video analysis.

</details>

#### InternVideo2 (2024) · [Paper](https://arxiv.org/abs/2403.15377) · [Code](https://github.com/OpenGVLab/InternVideo/tree/main/InternVideo2) · [Weights (gated)](https://huggingface.co/OpenGVLab/InternVideo2-Stage2_1B-224p-f4) · [Official](https://internvideo.github.io/)

Trains in three stages: masked video modeling, multimodal contrastive learning and next-token prediction.

<details>
<summary>Details</summary>

InternVideo2 builds motion features with masking, aligns video with audio and text, then adds autoregressive dialogue training. The paper evaluates encoders up to 6B parameters on recognition, retrieval, and understanding of long videos.

Training progresses from learning video content, to putting video, sound, and language into a common space, to conditioning language generation on the video. The order lets each stage use supervision appropriate to its output. The authors assemble aligned descriptions to make the cross-modal stage more useful and scale the visual tower to several billion parameters. Their evaluation includes both recognition and open dialogue, so downstream results depend on which stage and interface are used.

</details>

#### V-JEPA (2024) · [Paper](https://arxiv.org/abs/2404.08471) · [Code](https://github.com/facebookresearch/jepa) · [Weights](https://github.com/facebookresearch/jepa#pretrained-models) · [Official](https://ai.meta.com/blog/v-jepa-yann-lecun-ai-model-video-joint-embedding-predictive-architecture/)

Learns video features by predicting masked regions in feature space.

<details>
<summary>Details</summary>

V-JEPA predicts held-out spatiotemporal features from visible context using a teacher encoder. A frozen model trained only on video works on tasks that emphasize motion and classification on still images.

A predictor sees the visible spatiotemporal regions and estimates embeddings that a teacher produced from the full clip. The targets are in latent space and can capture motion even when recovering exact pixels would be difficult or unnecessary. The authors use frozen encoders and probes for benchmarks that emphasize motion or appearance. Training on video alone also yields useful features for still images, giving a concrete test of what video supervision contributes beyond temporal recognition.

</details>

#### V-JEPA 2 (2025) · [Paper](https://arxiv.org/abs/2506.09985) · [Code](https://github.com/facebookresearch/vjepa2/tree/main/app/vjepa) · [Weights](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256) · [Official](https://ai.meta.com/blog/v-jepa-2-world-model-benchmarks/)

Trains V-JEPA on over 1M hours of video and applies it to robot planning.

<details>
<summary>Details</summary>

V-JEPA 2 learns from web video before adding action conditioning with a much smaller robot trajectory set. The paper demonstrates visual goal-conditioned planning and separately evaluates frozen video understanding and action anticipation.

The main model learns predictive video features before receiving action labels. A smaller action-conditioned model then predicts how representations will change under proposed robot movements. The policy can use those predictions to select actions expected to approach a goal image. The authors test planning in previously unseen settings and report recognition and anticipation results separately. These experiments distinguish the abilities of the pretrained encoder from the requirements of the planning setup that uses actions.

</details>

#### InternVideo-Next (2025) · [Paper](https://arxiv.org/abs/2512.01342) · [Code](https://github.com/OpenGVLab/InternVideo/tree/main/InternVideo-Next) · [Weights](https://huggingface.co/collections/OpenGVLab/internvideo-next)

Learns spatiotemporal features from unlabeled video by separating feature learning from latent prediction.

<details>
<summary>Details</summary>

The first stage builds a representation with masked video modeling, a conditional diffusion decoder and semantic guidance for the whole image. The second stage freezes the model from the first stage and learns to predict its features.

The released models expose `extract_features` for spatiotemporal embeddings. The collection also includes a separately labeled checkpoint from the first stage. The paper probes frozen features for tasks including action recognition and monocular video depth.

</details>

#### PE-AV (2025) · [Paper](https://arxiv.org/abs/2512.19687) · [Code](https://github.com/facebookresearch/perception_models/tree/main/apps/pe#4-pe-av-embedding) · [Weights](https://huggingface.co/facebook/pe-av-large) · [Official](https://ai.meta.com/blog/sam-audio/)

Extends Perception Encoder to audio, with joint embeddings for audio, video and text.

<details>
<summary>Details</summary>

PE-AV aligns audio, video, text, and different kinds of captions with ten pairwise contrastive objectives. The ablations show how additional pairing types improve zero-shot performance across modalities.

PE-AV learns a joint space from paired audio, video, and captions, with separate encoders for different inputs. The training recipe compares modality combinations and caption sources so that the model can learn from what is seen, what is heard, or both together. The authors test retrieval and recognition with inputs missing one of those signals. For a downstream application, that separation matters because a silent clip and a clip with informative audio should not be treated as the same kind of query.

</details>

#### OneVision-Encoder (2026) · [Paper](https://arxiv.org/abs/2602.08683) · [Code](https://github.com/EvolvingLMMs-Lab/OneVision-Encoder) · [Weights](https://huggingface.co/lmms-lab-encoder/onevision-encoder-large) · [Official](https://www.lmms-lab.com/posts/onevision_encoder/)

Selects patches the way a video codec does and encodes only the 3.1 to 25% that carry the most information.

<details>
<summary>Details</summary>

OneVision-Encoder treats video as sparse visual evidence and uses a shared 3D positional encoding for the retained tokens. Cluster discrimination pretraining supports both object identity and motion with fewer tokens sent to the language model.

The encoder borrows the distinction between visual content that changes and content that remains predictable across frames. It processes only selected spatial and temporal patches and uses their original 3D coordinates to preserve relative position in the resulting sequence. The training task clusters visual examples to build semantic features before connecting them to a language model. The evaluation pairs downstream accuracy with visual token count, which helps establish whether patch selection saves compute without discarding critical evidence.

</details>

#### TrajTok (2026) · [Paper](https://arxiv.org/abs/2602.22779) · [Code](https://github.com/hellomuffin/trajtok) · [Weights](https://huggingface.co/michaelzch001/trajtok-trajvitv2) · [Official](https://machinelearning.apple.com/research/trajtok)

Follows regions across video frames and pools their features into a few tokens per trajectory.

<details>
<summary>Details</summary>

TrajTok uses a [segmenter](https://huggingface.co/michaelzch001/trajtok-segmenter) to track which patches belong to the same region as it moves. A soft mask weights the patches when pooling their features. A second attention step refines each token using only the patches assigned to its trajectory. In the linked TrajViT-v2 model, `vision_proj` maps the class token to a single vector for the clip.

The authors also tested whether trajectories help a frozen video encoder recognize actions. With V-JEPA 2 ViT-H, TrajAdapter reached 87.2% top-1 accuracy on Kinetics-400 using one token per trajectory. A Perceiver of the same size with the same number of queries but no trajectory information reached 84.7%.

</details>

#### OmniStream (2026) · [Paper](https://arxiv.org/abs/2603.12265) · [Code](https://github.com/Go2Heart/OmniStream) · [Weights](https://huggingface.co/StreamFormer/OmniStream) · [Official](https://go2heart.github.io/omnistream/)

A causal backbone that processes video frame by frame for perception, reconstruction and action.

<details>
<summary>Details</summary>

OmniStream uses causal attention and 3D position encoding so frame features can be computed as frames arrive. A frozen backbone is tested for streaming reconstruction, visual reasoning, and previously unseen manipulation tasks.

Causal attention constrains the encoder to the frames available so far, making it suitable for incremental input. The same backbone is trained with feature learning, geometry, and language objectives so it can produce more than a global video label. Tests include frozen probes for video perception and learned heads for reconstructing scenes or controlling a robot. Those tasks make it possible to evaluate state updated over time separately from the accuracy of an offline video model.

</details>

#### V-JEPA 2.1 (2026) · [Paper](https://arxiv.org/abs/2603.14482) · [Code](https://github.com/facebookresearch/vjepa2/tree/main/app/vjepa_2_1) · [Weights](https://github.com/facebookresearch/vjepa2#v-jepa-21-pretrained-checkpoints)

Applies the predictive loss to visible tokens as well as masked ones, for better dense features.

<details>
<summary>Details</summary>

V-JEPA 2.1 supervises visible and masked tokens to make local features useful across space and time. The paper probes depth and navigation alongside action recognition to check that stronger dense features do not come at the expense of global transfer.

The revised recipe distributes supervision through multiple layers and increases emphasis on the spatial and temporal patch grid. Visible tokens receive targets alongside masked ones, giving the model a learning signal even for regions already in context. The authors evaluate local consistency with depth and tracking style tasks and retain global benchmarks such as Something-Something V2. The dense probes help determine whether the improved spatial behavior comes directly from the frozen representation.

</details>

#### Mage-ViT (2026) · [Paper](https://arxiv.org/abs/2607.24904) · [Code](https://github.com/microsoft/Mage/tree/main/mage_vl) · [Weights](https://huggingface.co/microsoft/Mage-ViT) · [Official](https://microsoft.github.io/Mage/vl/)

Encodes full anchor frames plus only the patches that change between them, based on codec motion vectors and residuals. Trained from scratch without labels.

<details>
<summary>Details</summary>

Mage-ViT uses motion and residual signals from compressed video to select changing patches between anchor frames. Integrated into Mage-VL, the encoder improves video understanding while reducing actual inference time in the reported setup.

The model reads a sparse set of anchor frames and allocates patches in predicted frames using signals available from the codec. A region containing new motion or appearance receives more attention than a static area that the earlier state already represents. The tokenizer learns from unlabeled images and video before the full multimodal system is trained. Evaluation reports both the realistic wall clock gain in streaming scenarios and accuracy on tasks that require detailed spatial and temporal evidence.

</details>

#### MoE-ViE (2026) · [Paper](https://arxiv.org/abs/2608.17402) · [Code](https://github.com/facebookresearch/moe_vie) · [Weights](https://huggingface.co/facebook/MoEViE-H14-448)

Image and video encoders trained with a CLIP objective with layers that use small experts.

<details>
<summary>Details</summary>

MoE-ViE compares layouts with smaller experts against dense encoders and conventional mixtures of experts. Load balancing and a specialized kernel help the quality gains translate into practical inference latency.

Finer experts give the encoder more combinations of active parameters per token than a standard expert layout. A revised balancing rule spreads work across those experts, and a dedicated inference kernel addresses the cost of routing many small computations. The comparisons include both static images and video and report latency in addition to FLOPs. That distinction matters because sparse execution can look attractive in arithmetic estimates while losing time to dispatch overhead.

</details>

#### LeVJEPA (2026) · [Paper](https://arxiv.org/abs/2608.27395) · [Code](https://github.com/MLO-lab/LeVJEPA) · [Weights](https://huggingface.co/galilai-group/LeVJEPA-VideoMix-Large) · [Official](https://levjepa.github.io/)

Brings the LeJEPA objective to video. Random token dropping cuts the pretraining cost.

<details>
<summary>Details</summary>

LeVJEPA regularizes embeddings across global and local clip views and uses random token dropping to reduce training cost. Compared with DINOv2 trained on individual frames at matched compute, the largest improvement is on tests that emphasize motion.

A single encoder sees multiple views of a video and is trained to align them with a distributional regularizer. Uniform random token dropping reduces the observed input substantially. The authors also test block causal attention so the same representation can be used where temporal information must flow forward. Their matched compute comparison with an encoder trained on individual frames separates gains on motion cues from gains on appearance recognition.

</details>

#### CoVisco (2026) · [Paper](https://arxiv.org/abs/2609.39924) · [Code](https://github.com/ernie-research/CoVisco) · [Weights](https://huggingface.co/ernie-research/CoVisco-L-14)

Takes codec data as input and condenses each video segment into a few learned tokens.

<details>
<summary>Details</summary>

CoVisco learns compact segment tokens inside the backbone and retains optional dense patches for detailed reasoning. The configuration that uses abstract tokens alone represents 64 frames with 400 visual tokens in the reported evaluation.

CoVisco lets a small set of abstract tokens collect information inside each segment during encoding, so the compressed interface is present during training. It can also retain selected patch features when a question needs precise local evidence. Segmented attention controls which information is shared across segments, limiting the cost of long inputs. The report evaluates compact embeddings for video retrieval and uses the same encoder in a multimodal system that can adjust the amount of visual detail it consumes.

</details>

#### Ocula (2026) · [Paper](https://arxiv.org/abs/2612.02359) · [Code](https://github.com/hku-sail/Ocula) · [Adapter](https://huggingface.co/Ocula-ASP/Ocula-Qwen3-VL-4B) · [Base model](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17) · [Official](https://ocula-asp.github.io/)

Chooses where to look next based on what it has already seen. Samples finely near the gaze and coarsely elsewhere.

<details>
<summary>Details</summary>

Ocula predicts the next gaze location from sparse observations and reuses those observations across questions. With matched patch and token budgets for the language model, it improves six of eight video QA benchmarks over uniform sampling.

The next glimpse is chosen from a representation built with sparse observations of the current input. The more detailed region gives the model detail near its predicted point of interest, and a coarser view supplies surrounding context. Since the encoder runs before individual questions, the same observations can be reused across several queries. Matched budget comparisons show where learned sampling is useful and where uniform sparse encoding already captures enough context.

</details>

#### CausalViT (2026) · [Paper](https://arxiv.org/abs/2612.11463) · [Official](https://causalvit.github.io/)

A causal video encoder that keeps a fixed amount of memory for past frames and scales to millions of tokens.

<details>
<summary>Details</summary>

CausalViT mixes tokens bidirectionally within each frame but processes frames causally across time. A bounded history representation makes long streams feasible while preserving spatial information for each observed frame.

CausalViT separates spatial interactions within the current frame from the flow of information between frames. It then caps the amount of stored history, so memory does not grow with the number of frames that have already been read. This is an engineering requirement for long streams where dense caching becomes impractical. The report tests long context and the fidelity of spatial representations, which expose different failure modes of aggressively compressing the past.

</details>

### Feature Upsampling

Methods that turn coarse encoder features into features for individual pixels.

#### FeatUp (2024) · [Paper](https://arxiv.org/abs/2403.10516) · [Code](https://github.com/mhamilton723/FeatUp) · [Weights](https://github.com/mhamilton723/FeatUp#using-pretrained-upsamplers) · [Official](https://mhamilton.net/featup.html)

Uses multiple views of the same image to reconstruct a feature map at a higher resolution.

<details>
<summary>Details</summary>

FeatUp learns a detailed feature map that reproduces the base encoder's observations under image transformations. A guided feed-forward variant and an implicit variant fitted to each image trade speed against flexibility.

FeatUp views the original backbone's output as a coarse observation of an underlying feature field. Crops, shifts, and other transformations generate additional observations, and the upsampler learns a field whose downsampled features agree with them. A guided filter can be reused across images, while the implicit variant is optimized for a single image. The method is evaluated with fixed downstream heads as well as end-to-end training, helping distinguish sharper features from changes to the task model.

</details>

#### FeatSharp (2025) · [Paper](https://arxiv.org/abs/2502.16025) · [Code](https://github.com/NVlabs/FeatSharp)

Combines several views of an image to sharpen features at low cost.

<details>
<summary>Details</summary>

FeatSharp joins image-guided upsampling with a mosaic of detailed tiles, then reconciles them using local attention. The sharper maps improve dense predictions and can serve as distillation targets for RADIO.

FeatSharp preserves local detail by encoding tiles separately and placing their features back into a shared mosaic. It combines that mosaic with the upsampled global view, then uses local attention to reconcile the two sources. This reduces artifacts where the same object appears differently in a local crop and a whole image. The paper tests the resulting feature maps on perception tasks and as supervisory targets for distillation, where consistency across crop boundaries matters.

</details>

#### LoftUp (2025) · [Paper](https://arxiv.org/abs/2504.14032) · [Code](https://github.com/andrehuang/loftup) · [Weights](https://huggingface.co/haiwen/loftup-dinov2b) · [Official](https://andrehuang.github.io/loftup-site/)

An upsampler that queries coordinates and uses the original image as a guide.

<details>
<summary>Details</summary>

LoftUp queries coarse features with coordinate-aware cross-attention guided by the original image. It trains by distilling its own predictions at high resolution and supports output grids at varying resolutions.

LoftUp treats feature extraction at high resolution as querying a continuous coordinate space. Visual cues from the original image help determine which coarse features belong at each requested position. The authors compare training objectives and use self-distilled targets to recover details that a simple resize would smooth away. The same upsampler can be queried at different output sizes, which is useful when segmentation, depth, and visual inspection require different feature grid resolutions.

</details>

#### JAFAR (2025) · [Paper](https://arxiv.org/abs/2506.11136) · [Code](https://github.com/PaulCouairon/JAFAR) · [Weights](https://github.com/PaulCouairon/JAFAR#-available-models) · [Official](https://jafar-upsampler.github.io/)

A lightweight upsampler that uses attention for any output resolution.

<details>
<summary>Details</summary>

JAFAR attends from detailed image features to semantic keys from a frozen backbone. Training at modest upsampling ratios generalizes to much finer output grids without labels at high resolution.

High resolution image features generate queries and modulate the coarse keys so attention can select semantically appropriate neighborhoods. The training loss only needs supervision at a lower resolution. This reduces the cost of learning the module and tests whether it genuinely learns a reusable spatial mapping. The paper compares it with previous upsamplers at several scales and downstream tasks, with the larger output sizes providing a meaningful test of generalization.

</details>

#### AnyUp (2025) · [Paper](https://arxiv.org/abs/2510.12764) · [Code](https://github.com/wimmerth/anyup) · [Weights](https://github.com/wimmerth/anyup/releases/tag/checkpoint) · [Official](https://wimmerth.github.io/anyup/)

Upsamples features from any backbone to any resolution without retraining.

<details>
<summary>Details</summary>

AnyUp uses a representation independent of the input feature space and windowed attention to lift coarse maps onto a finer grid. The same trained upsampler is tested on feature extractors it did not see during training.

Many learned upsamplers assume the input features are from a particular checkpoint. AnyUp builds its spatial operation independently of the specific feature basis, allowing it to work on unseen backbones. Windowed attention helps keep the cost practical when creating large output grids. The paper checks transfer between encoders and tested resolutions in addition to the quality of the underlying features. This makes it relevant for pipelines that change backbones regularly or combine features from several sources.

</details>

#### NAF (2025) · [Paper](https://arxiv.org/abs/2511.18452) · [Code](https://github.com/valeoai/NAF) · [Weights](https://github.com/valeoai/NAF/releases/tag/model) · [Official](https://valeoai.github.io/posts/cvpr-2026#naf-zero-shot-feature-upsampling-via-neighborhood-attention-filtering)

Upsamples features from any backbone with local attention guided by the input image.

<details>
<summary>Details</summary>

NAF computes local cross-scale weights from the image at its original resolution and applies them to arbitrary backbone features. This avoids training a separate upsampler for each feature space and also transfers to image restoration.

NAF derives upsampling weights from image neighborhoods at different scales. These weights let a fine pixel location draw on coarse feature positions that agree spatially and in appearance. Because the operation is guided by the image, the feature channels can come from encoders of different widths or training objectives. The authors test dense tasks and restoration, showing where learned filtering improves on fixed interpolation while retaining the flexibility needed for new backbones.

</details>

## Retrieval and Matching

### Instance and Place Retrieval

Global descriptors for finding similar images or recognizing the same object or place across changes in viewpoint and lighting.

#### NetVLAD (2015) · [Paper](https://arxiv.org/abs/1511.07247) · [Code](https://github.com/Relja/netvlad) · [Weights](https://github.com/Relja/netvlad#our-trained-networks) · [Official](https://www.di.ens.fr/willow/research/netvlad/)

A trainable VLAD pooling layer for place recognition.

<details>
<summary>Details</summary>

NetVLAD learns which local descriptors to assign to each cluster and pools their residuals into a global vector. A weakly supervised ranking loss uses Street View images of the same places over time.

Each spatial descriptor contributes to several learned visual clusters through soft assignment, and its residual from each cluster center is accumulated. The resulting vector can be indexed for nearest-neighbor search even though it summarizes many patches. Street View time series provide weak positives of the same place under changing conditions. The experiments test recognizable locations and retrieval datasets separately, so the paper measures both its intended place recognition use and transfer to conventional image search.

</details>

#### GeM (2017) · [Paper](https://arxiv.org/abs/1711.02512) · [Code](https://github.com/filipradenovic/cnnimageretrieval-pytorch) · [Weights](https://github.com/filipradenovic/cnnimageretrieval-pytorch#networks-with-projection-fc-layer-after-global-pooling) · [Official](https://cmp.felk.cvut.cz/cnnimageretrieval/)

A trainable pooling layer that generalizes max and average pooling, used for image retrieval.

<details>
<summary>Details</summary>

GeM learns the exponent of a generalized mean over each feature channel. Structure-from-motion reconstructions supply training pairs automatically, and the learned pooling improves landmark retrieval.

The pooling exponent controls how much strong local responses dominate a channel. One setting behaves like average pooling and larger values move toward max pooling, so the model can choose between diffuse and concentrated visual evidence. The paper mines positives and negatives using reconstructed landmarks instead of manually labeling an image pair dataset. It also studies descriptor whitening and query expansion, showing how training and retrieval settings both contribute to the final result.

</details>

#### DELG (2020) · [Paper](https://arxiv.org/abs/2001.05027) · [Code](https://github.com/tensorflow/models/tree/master/research/delf) · [Weights](https://github.com/tensorflow/models/tree/master/research/delf#pre-trained-models)

Global and local features from a single model, for image retrieval and re-ranking.

<details>
<summary>Details</summary>

DELG combines generalized-mean pooling for initial retrieval with attentive local descriptors for geometric re-ranking. A learned compression layer keeps the local descriptors compact enough for matching.

DELG uses a single image pass to produce a compact descriptor for fast search and selected keypoint features for the second stage. Candidate images can be retrieved with the global vectors, then checked for spatial agreement between local regions. Learned dimensionality reduction keeps those region vectors economical to store. Results on Revisited Oxford and Paris distinguish ranking quality from improvements after local verification, which matters when designing a search system with a fixed memory and latency budget.

</details>

#### DreamSim (2023) · [Paper](https://arxiv.org/abs/2306.09344) · [Code](https://github.com/ssundaram21/dreamsim) · [Weights](https://github.com/ssundaram21/dreamsim/releases/tag/v0.2.0-checkpoints) · [Official](https://dreamsim-nights.github.io/)

Learns which of two images looks more like a reference, even when all three depict the same kind of object.

<details>
<summary>Details</summary>

Two photographs of a dog can share a label yet differ in pose, color and framing. DreamSim learns how people weigh such differences using NIGHTS, a collection of synthetic image triplets with human judgments. The original ensemble concatenates features from DINO, CLIP and OpenCLIP and adapts the encoders with LoRA.

On the NIGHTS test set, the ensemble agreed with human choices in 96.16% of comparisons, outperforming the individual encoders before tuning. The benchmark uses triplets on which the annotators agreed. For retrieval, the released `model.embed` method lets you compute each image vector once and rank candidates by cosine distance to the query.

</details>

#### AnyLoc (2023) · [Paper](https://arxiv.org/abs/2308.00688) · [Code](https://github.com/AnyLoc/AnyLoc) · [Weights](https://github.com/AnyLoc/DINO/releases/tag/v1) · [Official](https://anyloc.github.io/)

Place recognition with frozen self-supervised features, without retraining or fine-tuning.

<details>
<summary>Details</summary>

Two photographs of the same street can look quite different when the camera moves. AnyLoc describes each image with patch features from a frozen encoder such as DINOv2. It assigns the patches to visual clusters, sums their differences from the corresponding centers and concatenates those sums into a single VLAD descriptor for retrieval.

The authors compare layers, attention features and pooling methods across environments ranging from cities to underwater scenes. They also test how well a vocabulary learned in one environment transfers to another. The linked release contains the VLAD cluster centers for several domains. The DINOv2 backbone is loaded separately.

</details>

#### SALAD (2023) · [Paper](https://arxiv.org/abs/2311.15937) · [Code](https://github.com/serizba/salad) · [Weights](https://github.com/serizba/salad#evaluation) · [Official](https://izquierdo.dev/salad.html)

Pools fine-tuned DINOv2 features with optimal transport and discards uninformative patches.

<details>
<summary>Details</summary>

SALAD assigns local descriptors to clusters with Sinkhorn optimal transport. A dustbin absorbs unhelpful regions before pooling, and a fine-tuned DINOv2 supplies the patch features.

Sinkhorn normalization distributes patch assignments across learned clusters while also considering how much evidence each cluster receives. Features such as blank walls or sky can contribute to the dustbin instead of dominating the place descriptor. The paper compares the pooling step with NetVLAD styles and combines it with a DINOv2 backbone adapted to the task. The resulting single vector can be indexed at search time, making the training more complex than deployment.

</details>

#### BoQ (2024) · [Paper](https://arxiv.org/abs/2405.07364) · [Code](https://github.com/amaralibey/Bag-of-Queries) · [Weights](https://github.com/amaralibey/Bag-of-Queries#trained-model-weights)

Uses learned queries to pool local image features into a single descriptor for visual place recognition.

<details>
<summary>Details</summary>

The model uses cross-attention to pool each image's local features with the same learned queries. The model concatenates and projects the query outputs, then normalizes the resulting vector for similarity search. The authors release both ResNet-50 and DINOv2 variants through the `get_trained_boq` PyTorch Hub entry point.

The paper measures retrieval recall on benchmarks for place recognition. The proposed method retrieves matches in one stage. The authors compare it with NetVLAD, MixVPR and methods that rerank the initial candidates.

</details>

#### MegaLoc (2025) · [Paper](https://arxiv.org/abs/2502.17237) · [Code](https://github.com/gmberton/MegaLoc) · [Weights](https://huggingface.co/gberton/MegaLoc)

One global descriptor trained on several datasets for place recognition, landmark retrieval and visual localization.

<details>
<summary>Details</summary>

MegaLoc mixes supervision from several retrieval datasets to learn one descriptor for related tasks. On LaMAR, replacing the retrieval stage alone improves an existing visual localization pipeline.

MegaLoc is motivated by the overlap between recognizing a previously visited place, retrieving images of a landmark, and selecting reference frames before localization. Training draws on datasets and techniques from more than one setting, then evaluates the same global vector on all three. The localization experiment changes the retrieval component while reusing the rest of the system. This provides evidence that better candidate ranking can improve pose estimation without rewriting the geometric solver.

</details>

### Local Features

Keypoints and dense features for matching locations or corresponding object parts across images. [LightGlue](https://github.com/cvg/LightGlue) can match features from SuperPoint, DISK and ALIKED.

#### DELF (2016) · [Paper](https://arxiv.org/abs/1612.06321) · [Code](https://github.com/tensorflow/models/tree/master/research/delf) · [Weights](https://github.com/tensorflow/models/tree/master/research/delf#pre-trained-models)

Learns which local features help identify the same landmark in different photographs.

<details>
<summary>Details</summary>

DELF learns from landmark labels for entire photographs. An attention network scores regions on convolutional feature maps at several scales. Each selected region comes with a descriptor and image coordinates, so a search system can check whether the matches agree geometrically.

The evaluation included photographs with no landmark to retrieve. Geometric verification rejected many spurious matches because the points in the two images did not fit a common transformation. The original TensorFlow checkpoint is labeled `Landmarks-Clean/Landmarks-Full`.

</details>

#### SuperPoint (2017) · [Paper](https://arxiv.org/abs/1712.07629) · [Code](https://github.com/magicleap/SuperPointPretrainedNetwork) · [Weights](https://github.com/magicleap/SuperPointPretrainedNetwork/blob/master/superpoint_v1.pth)

A self-supervised network that detects keypoints and computes their descriptors in one forward pass.

<details>
<summary>Details</summary>

SuperPoint applies perspective warps to unlabeled images to generate more repeatable keypoint supervision. A single fully convolutional network then predicts point locations and local descriptors for matching.

SuperPoint starts with a detector trained on synthetic shapes. It then observes real images under many known homographies and combines detections transferred back to the original coordinate system, creating more reliable pseudolabels. The fully convolutional model returns a keypoint score map and descriptors in one pass. Evaluations of repeatability and homography estimation connect the learned features to the basic requirements of matching the same physical point across images.

</details>

#### D2-Net (2019) · [Paper](https://arxiv.org/abs/1905.03561) · [Code](https://github.com/mihaidusmanu/d2-net) · [Weights](https://github.com/mihaidusmanu/d2-net#downloading-the-models)

One CNN that works as both keypoint detector and dense descriptor.

<details>
<summary>Details</summary>

D2-Net detects distinctive activations late in a dense CNN feature map, using the same features as descriptors. Training correspondences come from structure-from-motion, and the paper evaluates day–night and indoor localization.

D2-Net extracts a dense activation map and selects keypoints where the same representation is distinctive in space and across channels. Detection and description therefore share a late network representation, which can be more stable under lighting changes than early edge patterns. Training uses correspondences obtained from reconstructed scenes. The paper evaluates localization across day and night and indoor viewpoints, where stable matching is more valuable than simply detecting a large number of points.

</details>

#### R2D2 (2019) · [Paper](https://arxiv.org/abs/1906.06195) · [Code](https://github.com/naver/r2d2) · [Weights](https://github.com/naver/r2d2/blob/master/models/r2d2_WAF_N16.pt) · [Official](https://europe.naverlabs.com/blog/r2d2-repeatable-and-reliable-detector-and-descriptor/)

Learns where a keypoint will reappear in another view and how reliably its descriptor can identify the same point.

<details>
<summary>Details</summary>

A window on a building can be easy to detect from two viewpoints yet hard to distinguish from the windows next to it. R2D2 assigns separate scores to those two properties. At each pixel, a convolutional network predicts a descriptor with 128 components and a score for each property. At inference, the detector looks for local peaks and ranks candidates using both scores.

On HPatches, the authors measured mean matching accuracy within three pixels. Training with both maps gave 68.6%, compared with 51.2% without the repeatability map and 68.0% without the reliability map. Most of the gain in this experiment came from learning where to detect points.

</details>

#### DISK (2020) · [Paper](https://arxiv.org/abs/2006.13566) · [Code](https://github.com/cvlab-epfl/disk) · [Weights](https://github.com/cvlab-epfl/disk/blob/master/depth-save.pth)

Learns detection and description end to end with reinforcement learning.

<details>
<summary>Details</summary>

DISK samples local features from a learned distribution and rewards correct matches with a policy-gradient objective. It trains the detector and descriptor together and obtains dense matches that remain discriminative.

DISK treats keypoint selection and correspondence as stochastic during training, allowing the objective to reward correct matches even when the selection itself is discrete. A policy gradient updates the detector together with the descriptor. The authors show that selecting many points can remain useful if the descriptors are sufficiently discriminative. Pose accuracy, stereo, and reconstruction tests provide a direct link between the learned matching behavior and the quality of downstream geometry.

</details>

#### ALIKED (2023) · [Paper](https://arxiv.org/abs/2304.03608) · [Code](https://github.com/Shiaoming/ALIKED) · [Weights](https://github.com/Shiaoming/ALIKED/tree/main/models)

Computes descriptors only at keypoints, using sampling positions learned for each one.

<details>
<summary>Details</summary>

ALIKED learns deformable sampling offsets around each detected point and describes only those points. This avoids a full dense descriptor map and supports efficient matching, reconstruction, and relocalization.

ALIKED's descriptor head learns where to gather supporting features around each keypoint. Those sampling offsets can adapt to the structure of the local image, while processing only selected points avoids a full dense descriptor computation. The training loss also evaluates sparse reprojection candidates, reducing irrelevant supervision. The paper tests the method with several levels of model capacity and measures both matching accuracy and practical extraction cost.

</details>

#### DIFT (2023) · [Paper](https://arxiv.org/abs/2306.03881) · [Code](https://github.com/Tsingularity/dift) · [Weights](https://github.com/openai/guided-diffusion#download-pre-trained-models) · [Official](https://diffusionfeatures.github.io/)

Extracts dense features from a diffusion model to match corresponding parts of different objects.

<details>
<summary>Details</summary>

DIFT adds noise to an image and runs one denoising step. Activations from an intermediate block of the U-Net give a descriptor at each location. To find the counterpart of a point in another image, the authors search that image's feature map for the closest descriptor by cosine similarity. Averaging features over several noise samples makes the matches more stable.

The paper compares two diffusion models on SPair-71k. At a threshold of 10% of the bounding box size, the unconditional ADM matched 52.0% of keypoints correctly and Stable Diffusion matched 59.5%. The linked download table provides the ADM checkpoint as `256x256_diffusion_uncond.pt`. The method needs no additional training on matched points.

</details>

#### DeDoDe (2023) · [Paper](https://arxiv.org/abs/2308.08479) · [Code](https://github.com/Parskatt/DeDoDe/tree/dedode_pretrained_models) · [Weights](https://github.com/Parskatt/DeDoDe/releases/tag/dedode_pretrained_models)

Trains a keypoint detector and a descriptor network separately so either component can be reused with another method.

<details>
<summary>Details</summary>

DeDoDe learns where to look from points that can be tracked across photographs of a scene and reconstructed in 3D. A second network assigns a vector with 256 components to each selected location. The two stages can be evaluated independently by keeping a set of keypoints fixed and changing how they are described.

On MegaDepth-1500, replacing the DISK descriptors with DeDoDe-B while keeping the DISK keypoints raised the relative pose AUC at 5° from 35.0 to 41.5. Using both DeDoDe components yielded 49.4. The links point to the original release because newer versions of the repository load the v2 detector by default.

</details>

#### XFeat (2024) · [Paper](https://arxiv.org/abs/2404.19174) · [Code](https://github.com/verlab/accelerated_features) · [Weights](https://github.com/verlab/accelerated_features/blob/main/weights/xfeat.pt)

A lightweight CNN for sparse or semi-dense matching on devices with limited compute.

<details>
<summary>Details</summary>

XFeat keeps early processing lightweight and preserves resolution for correspondences. The same encoder can return fast sparse keypoints or refine a semi-dense set of matches, with results reported in real time on a laptop CPU.

XFeat keeps the network narrow and delays some downsampling choices to retain enough spatial precision for matching. It produces descriptors along with confidence information that helps select reliable points or refine a coarse set of matches. The authors compare sparse and semi-dense use on relative pose and localization tasks. Runtime is measured on modest hardware as well as accelerators, because feature extraction can dominate the practical cost of a geometric pipeline.

</details>

### Multimodal Retrieval

Embedding models that put images, text and other inputs in one space for search.

#### ImageBind (2023) · [Paper](https://arxiv.org/abs/2305.05665) · [Code](https://github.com/facebookresearch/ImageBind) · [Weights](https://github.com/facebookresearch/ImageBind#imagebind-model) · [Official](https://ai.meta.com/blog/imagebind-six-modalities-binding-ai/)

One embedding space for images, text, audio, depth, thermal and IMU data. Every training pair includes an image or video.

<details>
<summary>Details</summary>

ImageBind uses images as a shared anchor for audio, depth, thermal, IMU, and language features. Modalities that never appeared together in training can still be compared in the same embedding space.

The encoders for the added modalities learn to match visual representations from paired observations, such as a video and its sound or an RGB image and its depth map. The vision-language space transfers this alignment to text without requiring direct supervision for every combination. The paper measures this property with cross-modal retrieval and classification and demonstrates feature arithmetic with mixed inputs. The strength of the starting visual encoder matters, especially when a downstream query uses modalities that were only indirectly aligned.

</details>

#### LanguageBind (2023) · [Paper](https://arxiv.org/abs/2310.01852) · [Code](https://github.com/PKU-YuanGroup/LanguageBind) · [Weights](https://huggingface.co/LanguageBind/LanguageBind_Video)

Aligns video, infrared, depth and audio with a frozen language encoder.

<details>
<summary>Details</summary>

LanguageBind uses contrastive training to align several sensor encoders with a frozen text tower pretrained on videos and captions. Text acts as the common reference for comparing modalities without direct pairings between all of them.

The text tower remains fixed as branches for other modalities learn to map their inputs into its embedding space. Shared captions supply semantic alignment even for sensor pairs that were never explicitly matched to one another. The paper tests audio, infrared, depth, and video models across 15 benchmarks. A practical consequence is that a new encoder can be added by aligning it to the existing text interface, provided the new modality has suitable caption supervision.

</details>

#### Nomic Embed Vision (2024) · [Paper](https://arxiv.org/abs/2406.18587) · [Code](https://github.com/nomic-ai/contrastors) · [Weights](https://huggingface.co/nomic-ai/nomic-embed-vision-v1.5) · [Official](https://www.nomic.ai/news/nomic-embed-vision)

An image encoder aligned to the embedding space of Nomic Embed Text v1.5.

<details>
<summary>Details</summary>

Nomic Embed Vision locks a pretrained text tower and optimizes an image tower against its existing embeddings. This supports image-to-text and text-to-image retrieval within the same space used for text search.

The method reverses the locked tower setup commonly used with a pretrained image model. A strong text embedding space stays fixed, and paired images teach the visual encoder how to locate itself in that space. The report tests whether alignment enables cross-modal retrieval while preserving text search behavior. This separation is useful for a service that already has a text index and wants to add visual items without rebuilding the language representation.

</details>

#### jina-clip-v2 (2024) · [Paper](https://arxiv.org/abs/2412.08802) · [Code](https://huggingface.co/jinaai/jina-clip-implementation) · [Weights](https://huggingface.co/jinaai/jina-clip-v2) · [Official](https://jina.ai/news/jina-clip-v2-multilingual-multimodal-embeddings-for-text-and-images/)

Multilingual image-text embeddings. Vectors can be shortened to save storage.

<details>
<summary>Details</summary>

jina-clip-v2 alternates between training on pairs of text and pairs of images and captions. Multilingual captions and visually rich documents broaden retrieval coverage, and the embedding can be truncated to trade storage against quality.

The text branch is trained with text relationships as well as paired images and captions, giving it a role in ordinary document search. Training data include multilingual captions and visually rich documents, allowing evaluation on more than English image retrieval. Matryoshka supervision gives the early dimensions of the vector meaning on their own. This provides a way to balance quality and storage when indexing many images or document pages alongside text.

</details>

#### VLM2Vec-V2 (2025) · [Paper](https://arxiv.org/abs/2507.04590) · [Code](https://github.com/TIGER-AI-Lab/VLM2Vec#vlm2vec-v2-unified-multimodal-embedding-for-videos-images-and-documents) · [Adapter](https://huggingface.co/VLM2Vec/VLM2Vec-V2.0) · [Base model](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct) · [Official](https://tiger-ai-lab.github.io/VLM2Vec/)

A general embedding model for images, videos and document pages, released with the MMEB-V2 benchmark.

<details>
<summary>Details</summary>

VLM2Vec-V2 learns embeddings from multiple kinds of visual and textual inputs using one contrastive framework. MMEB-V2 adds tasks such as temporal grounding, video classification, and retrieval of visually rich document pages.

VLM2Vec-V2 gives a single multimodal model both query and candidate inputs and learns to bring relevant items close in embedding space. MMEB-V2 broadens the tests beyond static images with tasks that require temporal information and visual documents that may contain text, tables, and layout cues. Results are broken down by task type because strong performance on image classification does not automatically predict useful video embeddings. The model provides a common baseline for comparing these different forms of input.

</details>

#### Qwen3-VL-Embedding (2026) · [Paper](https://arxiv.org/abs/2601.04720) · [Code](https://github.com/QwenLM/Qwen3-VL-Embedding) · [Weights](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B) · [Official](https://qwen.ai/blog?id=qwen3-vl-embedding)

Embeds text, images, document pages and video in one space, with inputs up to 32k tokens.

<details>
<summary>Details</summary>

Qwen3-VL-Embedding moves from contrastive training at scale to distillation from a relevance model. Its companion cross-encoder scores query–document pairs jointly and can re-rank an initial set of embedding matches.

The embedding branch uses the pretrained Qwen3-VL model as a common front end for inputs such as page images and video clips. A contrastive stage learns independent query and item representations, and distillation teaches finer relevance distinctions from a system that sees the pair together. At search time, the bi-encoder can produce a candidate set efficiently and the cross-encoder can score it more carefully. The report evaluates both roles on multimodal retrieval.

</details>

#### EmbeddingGemma 2 (2026) · [Paper](https://arxiv.org/abs/2610.37364) · [Code](https://github.com/huggingface/transformers/blob/main/src/transformers/models/embedding_gemma2/modeling_embedding_gemma2.py) · [Weights](https://huggingface.co/google/embeddinggemma-2) · [Official](https://blog.google/innovation-and-ai/technology/developers-tools/embeddinggemma-2/)

An open embedding model for text, images, audio and video. Loads only the modality encoders you need.

<details>
<summary>Details</summary>

EmbeddingGemma 2 combines a smaller backbone with dedicated modality encoders and a curriculum that expands modalities and objectives over time. The report uses the same model to evaluate retrieval using text, across modalities, and with mixed inputs.

EmbeddingGemma 2 uses a shared output space even when the requested input requires only one modality encoder. Its curriculum changes which modalities and objectives are introduced as training advances. The authors test separate inputs and mixed combinations because the same embedding should serve both if the model is used as a general retrieval interface. Comparisons against specialists and larger models examine the trade between embedding quality and the cost of running the needed branches.

</details>

#### WeMM-Embedding-Omni (2026) · [Paper](https://arxiv.org/abs/2612.15097) · [Code](https://github.com/Tencent/WeMM-Embedding) · [Weights](https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B) · [Official](https://tencent.github.io/WeMM-Embedding/)

Embeds interleaved text, images, audio and video with sound. Output vectors can be shortened to save index space.

<details>
<summary>Details</summary>

WeMM-Embedding-Omni combines broad contrastive alignment, multi-teacher distillation, and joint training on closed-set decisions. Its audio–video tests show a clear advantage from encoding sound and visual content together.

The model represents arbitrary mixtures of text, images, documents, and audio with one bi-encoder interface. Its training first creates broad modality alignment, then refines relevance with several teachers and adds batches that require selecting among known answers. The paper evaluates 0.9B through larger variants with mixtures of experts and allows the output vector to be shortened for indexing. Audio and audiovisual results provide evidence that preserving the sound stream adds useful information beyond visual embeddings.

</details>

## Encoders Built for Vision-Language Models

Each paper introduces a reusable way to build, train or extract features from a vision encoder. Open Details for the experiment that removes or replaces the proposed method and measures its effect. See the [selection criteria](CONTRIBUTING.md#vision-encoders-for-vision-language-models) and [document encoders](#documents).

<details>
<summary>Compare vision encoders in Hugging Face checkpoints</summary>

This table compares vision transformers used for image understanding across selected model families. Each family has one representative unless a release [changes the encoder architecture](CONTRIBUTING.md#hugging-face-comparison). For example, Qwen2-VL and Qwen2.5-VL share the same dimensions. Qwen2-VL uses global attention throughout, while Qwen2.5-VL uses local windows in 28 of its 32 layers.

Checkpoint names link to the full models and encoder names link to their configurations. The columns give the side length of each patch in pixels, the number of vision transformer blocks and the number of channels per patch inside those blocks.

| Hugging Face checkpoint | Vision encoder | Patch size (px) | Layers | Width |
|---|---|---:|---:|---:|
| [Aria Base 64K](https://huggingface.co/rhymes-ai/Aria-Base-64K) | [Aria ViT](https://huggingface.co/rhymes-ai/Aria-Base-64K/blob/main/config.json) | 14 | 27 | 1152 |
| [BLIP-2 OPT 2.7B COCO](https://huggingface.co/Salesforce/blip2-opt-2.7b-coco) | [EVA-CLIP ViT-g](https://huggingface.co/Salesforce/blip2-opt-2.7b-coco/blob/main/config.json) | 14 | 39 | 1408 |
| [DeepSeek-VL2 Small](https://huggingface.co/deepseek-ai/deepseek-vl2-small) | [SigLIP So400m](https://huggingface.co/deepseek-ai/deepseek-vl2-small/blob/main/config.json) | 14 | 27 | 1152 |
| [Eagle2 2B](https://huggingface.co/nvidia/Eagle2-2B) | [SigLIP](https://huggingface.co/nvidia/Eagle2-2B/blob/main/config.json) | 14 | 27 | 1152 |
| [Emu2 Chat](https://huggingface.co/BAAI/Emu2-Chat) | [EVA-CLIP E/14+](https://huggingface.co/BAAI/Emu2-Chat/blob/main/config.json) | 14 | 64 | 1792 |
| [ERNIE 4.5 VL 28B A3B](https://huggingface.co/baidu/ERNIE-4.5-VL-28B-A3B-PT) | [ViT with 2 × 2 merging](https://huggingface.co/baidu/ERNIE-4.5-VL-28B-A3B-PT/blob/main/config.json) | 14 | 32 | 1280 |
| [Gemma 3 4B](https://huggingface.co/google/gemma-3-4b-it) (gated) | [SigLIP](https://huggingface.co/google/gemma-3-4b-it/blob/main/config.json) | 14 | 27 | 1152 |
| [Gemma 4 31B](https://huggingface.co/google/gemma-4-31B-it) | [Gemma ViT with 2D RoPE](https://huggingface.co/google/gemma-4-31B-it/blob/main/config.json) | 16 | 27 | 1152 |
| [GLM-4.5V](https://huggingface.co/zai-org/GLM-4.5V) | [ViT with temporal patches](https://huggingface.co/zai-org/GLM-4.5V/blob/main/config.json) | 14 | 24 | 1536 |
| [Idefics 9B Instruct](https://huggingface.co/HuggingFaceM4/idefics-9b-instruct) | [OpenCLIP ViT-H](https://huggingface.co/HuggingFaceM4/idefics-9b-instruct/blob/main/config.json) | 14 | 32 | 1280 |
| [Idefics3 8B](https://huggingface.co/HuggingFaceM4/Idefics3-8B-Llama3) | [SigLIP So400m](https://huggingface.co/HuggingFaceM4/Idefics3-8B-Llama3/blob/main/config.json) | 14 | 27 | 1152 |
| [InternVL3.5 8B](https://huggingface.co/OpenGVLab/InternVL3_5-8B) | [InternViT](https://huggingface.co/OpenGVLab/InternVL3_5-8B/blob/main/config.json) | 14 | 24 | 1024 |
| [Janus-Pro 7B](https://huggingface.co/deepseek-ai/Janus-Pro-7B) | [SigLIP-L](https://huggingface.co/google/siglip-large-patch16-384/blob/main/config.json) | 16 | 24 | 1024 |
| [Kimi-VL A3B](https://huggingface.co/moonshotai/Kimi-VL-A3B-Instruct) | [MoonViT with spatial attention](https://huggingface.co/moonshotai/Kimi-VL-A3B-Instruct/blob/main/config.json) | 14 | 27 | 1152 |
| [Kimi K2.5](https://huggingface.co/moonshotai/Kimi-K2.5) | [MoonViT with spatiotemporal attention](https://huggingface.co/moonshotai/Kimi-K2.5/blob/main/config.json) | 14 | 27 | 1152 |
| [Kosmos-2](https://huggingface.co/microsoft/kosmos-2-patch14-224) | [ViT-L/14](https://huggingface.co/microsoft/kosmos-2-patch14-224/blob/main/config.json) | 14 | 24 | 1024 |
| [LFM2.5-VL 1.6B](https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B) | [SigLIP 2 NaFlex](https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B/blob/main/config.json) | 16 | 27 | 1152 |
| [Llama 3.2 11B Vision](https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct) (gated) | [ViT with local and global blocks](https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct/blob/main/config.json) | 14 | 32 local + 8 global | 1280 |
| [Llama 4 Scout 17B 16E](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct) (gated) | [ViT with RoPE and pixel shuffle](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct/blob/main/config.json) | 14 | 34 | 1408 |
| [LLaVA 1.5 7B](https://huggingface.co/llava-hf/llava-1.5-7b-hf) | [CLIP ViT-L](https://huggingface.co/llava-hf/llava-1.5-7b-hf/blob/main/config.json) | 14 | 24 | 1024 |
| [LLaVA-OneVision 7B](https://huggingface.co/llava-hf/llava-onevision-qwen2-7b-ov-hf) | [SigLIP](https://huggingface.co/llava-hf/llava-onevision-qwen2-7b-ov-hf/blob/main/config.json) | 14 | 26 | 1152 |
| [MiMo-VL 7B SFT](https://huggingface.co/XiaomiMiMo/MiMo-VL-7B-SFT) | [ViT with window and global attention](https://huggingface.co/XiaomiMiMo/MiMo-VL-7B-SFT/blob/main/config.json) | 14 | 32 | 1280 |
| [MiniCPM-V 4.5](https://huggingface.co/openbmb/MiniCPM-V-4_5) | [SigLIP 2](https://huggingface.co/openbmb/MiniCPM-V-4_5/blob/main/config.json) | 14 | 27 | 1152 |
| [MiniMax-VL-01](https://huggingface.co/MiniMaxAI/MiniMax-VL-01) | [CLIP ViT-L](https://huggingface.co/MiniMaxAI/MiniMax-VL-01/blob/main/config.json) | 14 | 24 | 1024 |
| [Molmo2 8B](https://huggingface.co/allenai/Molmo2-8B) | [ViT with features from two layers](https://huggingface.co/allenai/Molmo2-8B/blob/main/config.json) | 14 | 27 | 1152 |
| [Moondream2](https://huggingface.co/vikhyatk/moondream2) | [ViT with overlapping crops](https://huggingface.co/vikhyatk/moondream2/blob/main/config.py) | 14 | 27 | 1152 |
| [Ovis2 8B](https://huggingface.co/ATH-MaaS/Ovis2-8B) | [AIMv2 Huge](https://huggingface.co/ATH-MaaS/Ovis2-8B/blob/main/config.json) | 14 | 24 | 1536 |
| [Ovis2.5 9B](https://huggingface.co/ATH-MaaS/Ovis2.5-9B) | [SigLIP 2 with NaViT](https://huggingface.co/ATH-MaaS/Ovis2.5-9B/blob/main/config.json) | 16 | 27 | 1152 |
| [PaliGemma 3B PT](https://huggingface.co/google/paligemma-3b-pt-224) (gated) | [SigLIP So400m](https://huggingface.co/google/paligemma-3b-pt-224/blob/main/config.json) | 14 | 27 | 1152 |
| [Phi-3.5 Vision](https://huggingface.co/microsoft/Phi-3.5-vision-instruct) | [CLIP ViT-L](https://huggingface.co/openai/clip-vit-large-patch14-336/blob/main/config.json) | 14 | 24 | 1024 |
| [Pixtral 12B](https://huggingface.co/mistralai/Pixtral-12B-2409) | [Pixtral ViT with 2D RoPE](https://huggingface.co/mistralai/Pixtral-12B-2409/blob/main/params.json) | 16 | 24 | 1024 |
| [Qwen-VL Chat](https://huggingface.co/Qwen/Qwen-VL-Chat) | [OpenCLIP ViT-bigG](https://huggingface.co/Qwen/Qwen-VL-Chat/blob/main/config.json) | 14 | 48 | 1664 |
| [Qwen2-VL 7B](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct) | [ViT with global attention](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct/blob/main/config.json) | 14 | 32 | 1280 |
| [Qwen2.5-VL 7B](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | [ViT with window and global attention](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/main/config.json) | 14 | 32 | 1280 |
| [Qwen3-VL 8B](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | [SigLIP 2 with DeepStack](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/blob/main/config.json) | 16 | 27 | 1152 |
| [SkyworkVL 2B](https://huggingface.co/Skywork/SkyworkVL-2B) | [ViT with 448 px tiles](https://huggingface.co/Skywork/SkyworkVL-2B/blob/main/config.json) | 14 | 24 | 1024 |
| [SmolVLM 256M](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) | [SigLIP Base](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/blob/main/config.json) | 16 | 12 | 768 |

For standalone vision towers, see [InternViT 300M](https://huggingface.co/OpenGVLab/InternViT-300M-448px-V2_5), [InternViT 6B](https://huggingface.co/OpenGVLab/InternViT-6B-448px-V2_5) and [OryxViT](https://huggingface.co/THUdyh/Oryx-ViT).

</details>

#### Flamingo (2022) · [Paper](https://arxiv.org/abs/2204.14198) · [Official](https://deepmind.google/blog/tackling-multiple-tasks-with-a-single-visual-language-model/)

Compresses an image or an entire video clip into 64 visual tokens with a Perceiver Resampler.

<details>
<summary>Details</summary>

A frozen NFNet extracts a grid of features from each image or video frame. For video, Flamingo adds a learned time embedding to each grid to preserve the order of the frames. The resampler's queries attend to all the grids together and supply the language model with a fixed number of features.

The choice of resampler affected how well Flamingo used those 64 tokens. Across five tasks, the normalized score for Flamingo-3B fell from 70.7 to 66.7 when a standard transformer replaced the Perceiver. [MiniCPM-V 4.5](https://arxiv.org/abs/2509.18154) later grouped adjacent frames for resampling. This cut the average number of tokens per frame from 64 to 21.3 and improved VideoMME scores with and without subtitles.

</details>

#### BLIP-2 (2023) · [Paper](https://arxiv.org/abs/2301.12597) · [Code (archived)](https://github.com/salesforce/LAVIS/blob/main/lavis/models/blip2_models/blip2_t5.py) · [Weights](https://huggingface.co/Salesforce/blip2-flan-t5-xl) · [Official](https://www.salesforce.com/blog/blip-2/)

Uses 32 learned queries to connect a frozen image encoder to a frozen language model.

<details>
<summary>Details</summary>

The Querying Transformer (Q-Former) learns to match images to captions and generate descriptions. Its queries attend to the image patches and produce a 32 × 768 feature matrix. A second stage trains the Q-Former and a linear projection to turn those features into a visual prompt for the language model.

Learning to align images with text before connecting the language model proved important. Skipping this step reduced zero-shot VQAv2 accuracy with both Flan-T5-XL and OPT-6.7B. With OPT, accuracy kept falling as training continued. The full model with ViT-g and Flan-T5-XL reached 63.1% on VQAv2 validation.

</details>

#### InstructBLIP (2023) · [Paper](https://arxiv.org/abs/2305.06500) · [Code (archived)](https://github.com/salesforce/LAVIS/blob/main/lavis/models/blip2_models/blip2_t5_instruct.py) · [Weights](https://huggingface.co/Salesforce/instructblip-flan-t5-xl)

Uses the task instruction to guide which visual features the Q-Former extracts from an image.

<details>
<summary>Details</summary>

The frozen ViT produces the same patch features for every question about an image. Inside the Q-Former, the learned queries attend to the instruction and use it to select information from those patches. The language model receives the projected query states alongside the original instruction.

In the Flan-T5-XL experiments, the language model always saw the instruction. Giving it to the Q-Former as well raised accuracy from 63.4 to 70.4 on ScienceQA questions with images and from 25.1 to 32.7 on VizWiz. Both datasets were held out during instruction tuning.

</details>

#### Florence-2 (2023) · [Paper](https://arxiv.org/abs/2311.06242) · [Code](https://huggingface.co/microsoft/Florence-2-base/blob/main/modeling_florence2.py) · [Weights](https://huggingface.co/microsoft/Florence-2-base)

Trains one DaViT encoder to support captioning, object detection and segmentation through a shared vocabulary of words and coordinates.

<details>
<summary>Details</summary>

DaViT encodes the image before the model sees the task prompt. The vision tower's `forward_features_unpool` method returns the spatial features at this point. The decoder can describe an object in words, locate it with two box corners or trace its outline with a sequence of polygon vertices.

The authors varied the annotations while keeping the pretraining budget at 72 million examples. Adding region labels to supervision on whole images raised Flickr30k grounding recall at one from 62.0 to 79.1. Adding pixel labels gave the best segmentation result on RefCOCO at 31.6 mIoU, while grounding recall slipped to 78.1.

</details>

#### Vary (2023) · [Paper](https://arxiv.org/abs/2312.06109) · [Code](https://github.com/Ucas-HaoranWei/Vary-toy) · [Weights](https://huggingface.co/HaoranWei/Vary-toy)

Pairs CLIP with a specialist encoder for documents and charts while keeping the image sequence at 256 tokens.

<details>
<summary>Details</summary>

The specialist starts from SAM's image encoder and processes a 1024 × 1024 view. Two convolutions reduce its feature grid from 64 × 64 to 16 × 16, matching CLIP's grid. Vary-toy projects each grid separately and concatenates the two vectors at each position before passing them to Qwen-1.8B.

The specialist accounted for the gain on documents. In the [published study](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/00610.pdf), it scored 65.5 on DocVQA validation by itself, compared with 65.3 for the pair and 10.9 for CLIP alone. On the broader MM-Vet benchmark, adding the specialist to CLIP raised the score from 29.0 to 30.4.

</details>

#### QA-ViT (2024) · [Paper](https://arxiv.org/abs/2402.05472) · [Code](https://github.com/amazon-science/QA-ViT) · [Weights](https://github.com/amazon-science/QA-ViT#trained-checkpoints)

Lets image patches attend to the question in the upper layers of a frozen ViT.

<details>
<summary>Details</summary>

QA-ViT projects the question tokens to the same width as the image tokens and combines them in the ViT's existing attention layers. Only the outputs at image positions continue to the next block. This lets the question change what each patch represents without changing the size of the patch grid.

Where the question entered the ViT mattered. With CLIP and Flan-T5, VQAv2 accuracy rose from 70.0% to 72.0% when the upper layers saw the question and fell to 67.9% when the lower layers saw it. A fixed prompt in the same upper layers gave 70.1%, close to the original score.

</details>

#### LLaVA-HR (2024) · [Paper](https://arxiv.org/abs/2403.03003) · [Code](https://github.com/luogen1996/LLaVA-HR) · [Weights](https://huggingface.co/favor123/llava-hr-7b-sft-1024)

Adds fine detail from ConvNeXt to the patch features of a ViT that sees a smaller view of the image.

<details>
<summary>Details</summary>

At several depths, an adapter aligns the ConvNeXt features with the ViT grid. A gate uses pooled features from both branches to decide how much detail to add. The language model receives one sequence of ViT patches, even when ConvNeXt processes a 1024 × 1024 image.

At 768 × 768 pixels, passing features from ConvNeXt to the ViT scored 64.4 on TextVQA, compared with 62.8 in the reverse direction and 59.4 for the ViT alone.

</details>

#### S² (2024) · [Paper](https://arxiv.org/abs/2403.13043) · [Code](https://github.com/bfshi/scaling_on_scales) · [Adapter](https://huggingface.co/bfshi/llava-v1.5-7b-s2-lora) · [Base model](https://huggingface.co/lmsys/vicuna-7b-v1.5)

Combines features from several image scales into a single patch grid using the same frozen encoder.

<details>
<summary>Details</summary>

S² divides larger views into tiles that match the encoder's usual input size. It reassembles the tile features, resizes each feature map to a common grid and concatenates the vectors at corresponding positions. Each extra scale adds channels to the visual tokens while the sequence length stays fixed.

On ADE20K, DINOv2-B reached 56.9 mIoU by concatenating features from three scales and 55.7 by adding them. Each extra view still requires another pass through the encoder. With OpenCLIP-L, adding a 448 × 448 view to a 224 × 224 image raised the TextVQA score from 53.8 to 55.9 and the cost of encoding from 79.4 to 389.1 GFLOPs.

</details>

#### BRAVE (2024) · [Paper](https://arxiv.org/abs/2404.07204) · [Official](https://broadening-vlms.epfl.ch/)

Combines features from five frozen vision encoders into 160 visual tokens guided by the task prompt.

<details>
<summary>Details</summary>

BRAVE projects the patch features from CLIP, EVA-CLIP, SILC, ViT-e and DINOv2 to a common width and concatenates them into one sequence. In the MEQ-Former, learned queries interact with the question or caption prompt and attend to patches from all five encoders. The resulting query states form the visual input to Flan-T5.

With the same five encoders and Flan-T5-XL at 224 × 224 pixels, replacing five separate Q-Formers with one MEQ-Former cut the number of trainable parameters from 605M to 116M. COCO captioning improved from 140.9 to 145.2 CIDEr and VQAv2 accuracy rose from 78.5% to 79.6%.

</details>

#### MoVA (2024) · [Paper](https://arxiv.org/abs/2404.13046) · [Code](https://github.com/TempleX98/MoVA) · [Weights](https://huggingface.co/zongzhuofan/llama3-mova-8b)

Uses the image and question to choose which of seven specialist encoders should contribute to the CLIP patch features.

<details>
<summary>Details</summary>

The language model reads a coarse view of the image, the question and a description of each expert. It can select SAM for segmentation or DePlot for charts. In the MoV-Adapter, CLIP patches attend to the selected feature maps and a learned gate weights each expert's contribution.

Choosing experts for each question helped especially on documents. MoVA scored 81.3 on DocVQA, compared with 73.7 when it ran all seven experts and 71.6 when it picked them at random. On GQA, the gain over using every expert was smaller, from 63.4 to 64.8.

</details>

#### DeepStack (2024) · [Paper](https://arxiv.org/abs/2406.04334) · [Code](https://github.com/MengLcool/DeepStack-VL) · [Weights](https://huggingface.co/menglc/deepstack-l-vicuna-7b) · [Official](https://deepstack-vl.github.io/)

Adds detail from image crops to successive transformer layers without lengthening the visual input sequence.

<details>
<summary>Details</summary>

DeepStack-V runs the full image and four crops through the same early ViT blocks. It arranges the crop features into four grids aligned with the full image and adds one grid to the image tokens at each of the next four blocks. The linked DeepStack-L checkpoint makes these additions inside the language model.

Across seven tasks, a fine-tuned ViT-L averaged 48.5 without stacking, 41.2 when stacking began immediately after patch embedding and 51.3 when it began after block 20 of 24. [Qwen3-VL](https://arxiv.org/abs/2511.21631) later fed features from three depths of one ViT into the first three language layers. With 200B pretraining tokens, this raised the 15B-A2B model's average across 11 benchmarks from 74.7 to 76.0.

</details>

#### FastVLM (2024) · [Paper](https://arxiv.org/abs/2412.13303) · [Code](https://github.com/apple-aiml-research/ml-fastvlm) · [Weights](https://huggingface.co/apple/FastVLM-0.5B) · [Official](https://machinelearning.apple.com/research/fast-vision-language-models)

Delays self-attention in FastViT until the feature grid reaches 1/32 of the input width and height.

<details>
<summary>Details</summary>

FastViTHD adds a fifth stage to FastViT. The first three stages use convolutional RepMixer blocks and the last two use self-attention. A 1024 × 1024 image produces a final grid of 16 × 16 features, or 256 visual tokens before projection.

On an M1 MacBook Pro, FastViTHD encoded images faster at every tested resolution than a FastViT with four stages and the same parameter count. With Vicuna 7B and 256 visual tokens, FastViTHD at 1024 × 1024 and ConvNeXt-XXL at 512 × 512 both averaged 63.9 across five tasks. Encoding took 235.6 ms and 397.1 ms respectively.

</details>

#### PS3 (2025) · [Paper](https://arxiv.org/abs/2503.19903) · [Code](https://github.com/NVlabs/PS3) · [Weights](https://huggingface.co/nvidia/PS3-4K-SigLIP2) · [Official](https://nvlabs.github.io/PS3/)

Learns where to look in images up to 4K by matching regional captions to patches inside annotated boxes.

<details>
<summary>Details</summary>

PS3 encodes the whole image at 378 × 378 pixels, then uses the same ViT to examine selected patches at higher resolutions. The patches can attend to the cached features of the whole image. In `PS3VisionModel`, `num_look_close` controls how many times to select and encode patches. The output `last_hidden_state` combines tokens from all scales.

When the model could examine only 44% of the patches at higher resolution, the question helped it decide where to look. Across seven benchmarks, selection guided by the question averaged 61.0% accuracy, compared with 59.7% for visual saliency and 52.3% for random selection. Each method used the same patch budget in training and evaluation.

</details>

#### Zero-Shot Vision Encoder Grafting (2025) · [Paper](https://arxiv.org/abs/2505.22664) · [Code](https://github.com/facebookresearch/zero) · [Weights](https://huggingface.co/tomg-group-umd/zero-model-checkpoints)

Trains a vision encoder and adapter with a smaller copy of the target language model, then transfers both to the full model without further training.

<details>
<summary>Details</summary>

The surrogate keeps Llama's early layers and replaces a group of later layers with one trainable transformer block. Once that block is trained, the authors freeze the surrogate and tune the ViT and adapter together. The same adapter maps the ViT's patch features into the original decoder's input space.

After transfer to Llama-3B, SEED-Bench accuracy was 53.1% when the surrogate replaced 11 late layers and 25.3% when it replaced 11 early layers. With Llama-70B, switching from direct training with the frozen decoder to a 37B surrogate raised SEED-Bench accuracy from 59.8% to 65.4%. GQA accuracy fell from 54.4% to 51.9%.

</details>

#### GranViT (2025) · [Paper](https://arxiv.org/abs/2510.21501)

Teaches an encoder to recover the features of individual object crops from a single view of the whole image.

<details>
<summary>Details</summary>

A frozen language model supervises captions for whole images and individual bounding boxes. A teacher tracks a moving average of the student's weights and encodes each object crop separately. RoIAlign extracts the corresponding region from the student's patch grid so training can match the two sets of features. The student stays frozen when paired with a new language model.

Starting from SigLIP 2, training on 8 million image and region caption pairs raised the fine-grained recognition score from 73.20 to 75.06. Adding crop distillation brought it to 75.55. Reasoning scores fell from 51.09 to 49.89 with caption training and recovered to 50.32 with distillation.

</details>

#### LLaVA-UHD v3 (2025) · [Paper](https://arxiv.org/abs/2511.21150) · [Code](https://github.com/thunlp/LLaVA-UHD) · [Weights](https://huggingface.co/Sishxo/LLaVA-UHD-v3)

Introduces ViT-UHD, which progressively merges neighboring tokens while encoding the whole image at its native resolution.

<details>
<summary>Details</summary>

ViT-UHD starts with small patches on a single grid. Within each 2 × 2 window, a small network combines each token with the window average to predict a weight per feature channel. The weighted sum replaces four tokens with one. The final grid supplies the visual features before projection.

For a 1024 × 1024 image with patches of 16 × 16 pixels, pooling at layers 4 and 18 reduced 4,096 tokens to 256. Replacing average pooling with learned weights raised the overall score from 59.2 to 60.7 and the score on OCR and chart tasks from 53.4 to 55.6. Time to first token rose from 82 to 83 ms.

</details>

#### Penguin-Encoder (2026) · [Paper](https://arxiv.org/abs/2603.06569) · [Code](https://github.com/tencent-ailab/Penguin-VL) · [Weights](https://huggingface.co/tencent/Penguin-Encoder) · [Official](https://penguin-vl.github.io/)

Turns a language model pretrained on text into a vision transformer.

<details>
<summary>Details</summary>

Penguin-Encoder gives Qwen3-0.6B bidirectional attention so each patch can attend to the whole image. It uses 2D rotary embeddings to track patch positions across different image shapes. The encoder learns to match both a teacher's patch vectors and the similarities between pairs of patches.

In experiments with 24M examples for encoder pretraining, random initialization gave a mean score of 31.3 across five tasks. Starting from Qwen3 weights raised the mean to 34.6. Omitting the loss on patch relationships reduced it to 33.3.

</details>

#### HIVE (2026) · [Paper](https://arxiv.org/abs/2604.00086) · [Code](https://github.com/eugenelet/HIVE)

Uses a small language model to supervise several layers of a vision encoder during pretraining.

<details>
<summary>Details</summary>

HIVE connects a quarter of the vision blocks to cross-attention layers in MobileLLM-350M. In CLIP, the connections span the encoder at regular intervals. In SigLIP, they concentrate in the later layers. After pretraining, the authors remove the connections and pair the frozen SigLIP encoder with Llama-3.2-1B-Instruct through a standard LLaVA projector.

With the same training and transfer procedure, SigLIP reached 51.01% on OK-VQA with hierarchical cross-attention and 46.19% with ordinary self-attention. The original SigLIP scored 48.78% without extra pretraining. On ScienceQA, HIVE improved only slightly over the original encoder, from 62.34% to 63.12%.

</details>

#### LLaVA-UHD v4 (2026) · [Paper](https://arxiv.org/abs/2605.08985) · [Code](https://github.com/THUMAI-Lab/LLaVA-UHD-v4) · [Weights](https://huggingface.co/PhoenixGS/LLaVA-UHD-v4-8M)

Reuses the weights of a pretrained ViT block to merge each 2 × 2 window of patches into one token.

<details>
<summary>Details</summary>

SigLIP 2 encodes a thumbnail of the whole image and processes individual slices at high resolution. After the sixth block, the four patches in each window attend to one another before a small MLP combines them. The remaining vision blocks process a quarter as many tokens. The connector reduces the sequence by another factor of four before it reaches Qwen3-8B.

Reusing the preceding block's weights helped most when the patches could first exchange information. At the same depth and overall compression factor of 16, reusing weights raised the mean score across eight benchmarks from 70.1 to 70.7 with window attention and from 69.8 to 69.9 without it.

</details>

#### LiteFrame (2026) · [Paper](https://arxiv.org/abs/2605.17260) · [Official](https://jjihwan.github.io/projects/LiteFrame/)

Trains a compact video encoder to predict the tokens a larger teacher produces after pooling across space and time.

<details>
<summary>Details</summary>

LiteFrame interleaves spatial attention with depthwise temporal convolutions. The student progressively shrinks the patch grid and reduces the number of time steps. It learns to match the teacher's pooled features and supplies the language model with an average of 16 tokens per input frame.

On clips of 128 frames, the choice of training target mattered most before adapting the language model. The same student averaged 43.8% accuracy when trained to reconstruct the teacher's dense features and 62.8% when trained to predict pooled tokens. After adaptation, the gap narrowed to 61.5% versus 63.4%.

</details>

#### Stateful Visual Encoder (2026) · [Paper](https://arxiv.org/abs/2606.04433) · [Code](https://github.com/StatefulVisualEncoders/StatefulVisualEncoders) · [Official](https://statefulvisualencoders.github.io/)

Carries patch features from one image to the next so the encoder can detect changes as it processes a sequence.

<details>
<summary>Details</summary>

In the Cross+FFN variant, each patch in the current image can attend to any patch in the previous image. A feed-forward layer integrates the retrieved features before each ViT block applies self-attention. The resulting features serve both as input to the language projector and as memory for the next image.

On CLEVR-Multi-Change scenes with 30 to 40 objects, the model identified the type of change with 91.1% accuracy when it encoded each image independently. Adding cross-attention alone lowered accuracy to 89.3%. Following it with a feed-forward layer raised accuracy to 92.7%, compared with 91.6% for a self-attention variant with the same capacity.

</details>

#### ViQ (2026) · [Paper](https://arxiv.org/abs/2606.27313) · [Code](https://github.com/yuxumin/ViQ) · [Weights](https://huggingface.co/XuminYu/ViQ_weights)

Encodes images as discrete patch codes that can be cached and reused across language model training runs.

<details>
<summary>Details</summary>

ViQ adapts SigLIP 2 to images of different sizes and learns a compact representation of each patch. It expands each patch into a 2 × 2 grid and applies finite scalar quantization (FSQ) to produce four codes. A projection turns the four codes back into one visual token, preserving the original sequence length.

With the same Qwen2.5-3B training setup, applying SimVQ directly to the original features averaged 60.9 across eight benchmarks. Training a bottleneck with L2 normalization before applying SimVQ raised the mean to 66.6. Switching to FSQ with the same bottleneck raised it to 67.9.

</details>

#### SigLIP-HD (2026) · [Paper](https://arxiv.org/abs/2607.09488) · [Code](https://github.com/LiheYoung/SigLIP-HD) · [Weights](https://huggingface.co/LiheYoung/SigLIP-HD)

Teaches SigLIP 2 to capture detail from two image resolutions using a single 512 × 512 view at inference.

<details>
<summary>Details</summary>

A frozen SigLIP 2 teacher encodes the full image at 512 × 512 and four tiles from a 1024 × 1024 view. It resizes the combined tile features to the original 32 × 32 grid and averages the two grids. The student learns to match that average at each patch and retains the original output of 1,024 vectors per image.

The student averaged 50.7 across eight tasks when the teacher used only the 1024 × 1024 view. Adding the smaller view raised the mean to 54.6. In LLaVA-1.5 with a frozen encoder and 512 × 512 inputs, replacing SigLIP 2 with SigLIP-HD raised DocVQA from 32.2 to 34.7 and HRBench from 41.3 to 46.2.

</details>

#### UltraViT (2026) · [Paper](https://arxiv.org/abs/2607.23373)

Trains a compact vision encoder by alternating between two frozen language decoders of different sizes.

<details>
<summary>Details</summary>

UltraViT uses latency measurements on mobile hardware to choose how each stage mixes spatial features. It first learns to match a teacher's patch vectors and pooled image representation. During generative pretraining, the encoder learns from the text predictions of two frozen Qwen2 decoders. The authors then use it as the vision tower in LLaVA-OneVision.

The authors varied the decoder while keeping the same starting weights for the vision encoder. Alternating between the two decoders gave the best InfoVQA score at 47.9, ahead of 46.8 for the larger decoder and 44.7 for the smaller one. The larger decoder alone did slightly better on DocVQA, scoring 72.0 against 71.8.

</details>

## Domain-Specific Encoders

### Robotics

#### MVP (2022) · [Paper](https://arxiv.org/abs/2203.06173) · [Code](https://github.com/ir413/mvp) · [Official](https://tetexiao.com/projects/mvp)

Masked pretraining on natural images, with the frozen encoder used for motor control.

<details>
<summary>Details</summary>

MVP freezes a backbone pretrained with masked image modeling while learning controllers from pixels. The authors find that diverse natural and egocentric imagery can support manipulation better than the supervised encoders in their comparisons.

The authors train one visual representation with masked image modeling and freeze it across several control problems. Policies are learned on top from image observations, which provides a controlled way to compare visual pretraining sources. Diverse images from real environments help in several manipulation experiments. The results show when a representation can replace manually designed observations in the tested setup, and the comparison with state access provides a useful upper reference for some tasks.

</details>

#### R3M (2022) · [Paper](https://arxiv.org/abs/2203.12601) · [Code (archived)](https://github.com/facebookresearch/r3m) · [Weights](https://huggingface.co/surajnair/r3m-50) · [Official](https://sites.google.com/view/robot-r3m/)

Pretrained on Ego4D human video for robot manipulation.

<details>
<summary>Details</summary>

R3M combines time-contrastive learning, video–language alignment, and a sparsity penalty on Ego4D. A frozen encoder supports manipulation across 12 simulated tasks and real robot experiments with few demonstrations.

R3M exploits temporal information in everyday human video. Nearby events and language help associate features with ongoing activity, and the regularizer encourages a compact representation. The visual weights remain fixed when a policy learns to control a robot, keeping the comparison focused on the representation. Simulation and real manipulation experiments measure how much that prior helps when demonstrations are limited, especially in settings with distracting backgrounds.

</details>

#### VIP (2022) · [Paper](https://arxiv.org/abs/2210.00030) · [Code (archived)](https://github.com/facebookresearch/vip) · [Weights](https://github.com/facebookresearch/vip#vip-usage-examples) · [Official](https://sites.google.com/view/vip-rl)

Learns a representation from human video that doubles as a reward function.

<details>
<summary>Details</summary>

VIP learns an embedding in which distance to a goal image reflects progress along a trajectory. The learned distance can supply a dense reward from unlabeled videos without requiring recorded actions.

VIP models goal progress from human videos as a value estimation problem. Training encourages frames that are closer to an eventual outcome in a clip to receive embeddings useful for estimating progress toward that goal. A controller or planner can then use distance in the learned space as a reward signal. The paper evaluates this behavior in robot tasks, making the representation's usefulness as a reward a separate criterion from its usefulness as a policy input.

</details>

#### Voltron (2023) · [Paper](https://arxiv.org/abs/2302.12766) · [Code](https://github.com/siddk/voltron-robotics) · [Weights](https://github.com/siddk/voltron-robotics#voltronavailable_models) · [Official](https://sites.google.com/view/voltron-robotics)

Learns robot representations from human videos and their captions.

<details>
<summary>Details</summary>

Voltron uses language conditioning and generation to shape what an image representation retains from human videos. Its experiments contrast tasks that need precise local visual detail with tasks that benefit from broader semantics.

Voltron studies the tension between preserving fine visual detail and learning task semantics. It trains with captions in different roles, including using language to condition reconstruction or asking visual features to support language generation. The evaluations span several forms of robot perception and behavior learning, so improvements can be tied to the kind of information a task needs. The comparison is helpful when choosing between an encoder trained for reconstruction and one trained mainly for language alignment.

</details>

#### VC-1 (2023) · [Paper](https://arxiv.org/abs/2303.18240) · [Code](https://github.com/facebookresearch/eai-vc) · [Weights](https://huggingface.co/facebook/vc1-large) · [Official](https://eai-vc.github.io/)

Compares pretrained encoders on 17 robot tasks and finds no single winner. The released model is trained on egocentric video and ImageNet.

<details>
<summary>Details</summary>

VC-1 introduces CortexBench and compares frozen visual backbones across navigation, locomotion, and manipulation. The encoder trained with MAE improves overall performance, though the strongest choice varies across tasks.

CortexBench spans several embodied settings, including navigation, locomotion, and manipulation. The authors compare common pretrained backbones and then build a masked autoencoder from several egocentric video sources plus ImageNet. They examine how model scale, pretraining data, and downstream adaptation change the ranking. This makes VC-1 useful as both a checkpoint and a study of transfer. A backbone that leads on one component of the suite can lose on a task that needs a different combination of spatial and semantic cues.

</details>

#### SPA (2024) · [Paper](https://arxiv.org/abs/2410.08208) · [Code](https://github.com/HaoyiZhu/SPA) · [Weights](https://huggingface.co/HaoyiZhu/SPA)

Gives a plain ViT 3D awareness through neural rendering.

<details>
<summary>Details</summary>

SPA uses differentiable rendering from multiple viewpoints to teach a ViT spatially structured features. The paper tests frozen visual representations in a broad set of simulated manipulation and embodied policy-learning tasks.

SPA attaches a rendering objective to a vision backbone and trains it on observations of scenes from multiple views. Reconstructing views encourages the features to encode geometry that an ordinary image objective may leave implicit. The paper then freezes the encoder for policy learning and tests transfer across several simulators and task types. This evaluation checks whether better spatial features benefit decision making beyond a standalone reconstruction result.

</details>

#### DeFM (2026) · [Paper](https://arxiv.org/abs/2601.18923) · [Code](https://github.com/leggedrobotics/defm) · [Weights](https://huggingface.co/leggedrobotics/defm) · [Official](https://de-fm.github.io/)

DINO self-distillation on 60M depth images, for robots with depth sensors.

<details>
<summary>Details</summary>

DeFM trains an encoder that uses only depth images with self-distillation and normalization that preserves metric cues across scales. The evaluation covers depth-based recognition and robot tasks as well as transfer from simulation to real depth sensors.

A depth image supplies geometric structure directly, but sensors and preprocessing can express the same distance range in different ways. DeFM uses normalization designed to retain metric information while training across many examples and sensors. The resulting features are evaluated both as visual embeddings and as inputs to robot policies. Simulation to real tests matter because a representation that memorizes simulator artifacts may perform well on held out scenes from the same source but fail on physical depth measurements.

</details>

### Medicine

#### BiomedCLIP (2023) · [Paper](https://arxiv.org/abs/2303.00915) · [Code](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/blob/main/biomed_clip_example.ipynb) · [Weights](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224)

CLIP trained on 15 million pairs of figures and captions from biomedical articles.

<details>
<summary>Details</summary>

BiomedCLIP learns from figures and captions drawn from open biomedical literature, spanning multiple image types. The paper evaluates retrieval and classification, including transfer to radiology datasets despite the broader pretraining domain.

PMC-15M collects figure and caption pairs from open biomedical articles and gives the model a much broader visual mix than a corpus limited to one scan type. The encoder learns a joint space through contrastive training and is evaluated on retrieval, prompt based classification, and transfer. The radiology examples show that broad pretraining can help a specialty dataset. These are benchmark comparisons, with the relevant evidence tied to the named datasets and protocols.

</details>

#### MedSAM (2023) · [Paper](https://arxiv.org/abs/2304.12306) · [Code](https://github.com/bowang-lab/MedSAM) · [Weights](https://huggingface.co/wanglab/medsam-vit-base)

SAM fine-tuned on 1.57M image-mask pairs from 10 medical imaging modalities.

<details>
<summary>Details</summary>

MedSAM adapts promptable segmentation using medical images and masks across ten modalities. Internal and external benchmarks test how well one model segments varied anatomical structures and lesions from box prompts.

MedSAM keeps the image and prompt interface familiar from SAM and adapts the segmentation system to medical images. Bounding boxes tell the model which anatomy or finding to outline. The training set combines modalities and many segmentation targets so the shared model can learn across imaging settings. The external validation tests matter because scanner, site, and protocol differences can change appearance. Its reported performance is for prompted segmentation on those datasets.

</details>

#### CONCH (2023) · [Paper](https://arxiv.org/abs/2307.12914) · [Code](https://github.com/mahmoodlab/CONCH) · [Weights (gated)](https://huggingface.co/MahmoodLab/CONCH) · [Official](https://news.massgeneralbrigham.org/en/mass-general-brigham-researchers-develop-ai-foundation-models-to-advance-pathology)

An image-text model for pathology, trained on over 1.17M image-caption pairs.

<details>
<summary>Details</summary>

CONCH combines histology pretraining at scale with caption alignment. The evaluation spans tile and slide classification, segmentation, captioning, and retrieval between pathology images and text.

CONCH uses an image encoder and language aligned training to capture the visual patterns and terminology of histopathology. The paper evaluates embeddings for individual images directly and also aggregates them when predicting from a whole slide. Text can be used to retrieve images or supply semantic supervision, while caption generation is evaluated separately. The breadth of 13 benchmarks distinguishes a reusable pathology representation from an encoder trained only for a single type of tissue or label.

</details>

#### PLIP (2023) · [Paper](https://pubmed.ncbi.nlm.nih.gov/37592105/) · [Code](https://github.com/PathologyFoundation/plip) · [Weights](https://huggingface.co/vinid/plip) · [Official](https://hai.stanford.edu/news/ai-researchers-tap-medical-twitter-create-powerful-new-analysis-tool)

CLIP fine-tuned on 208,414 pathology images with descriptions that clinicians shared on Twitter and other public forums.

<details>
<summary>Details</summary>

PLIP adapts CLIP to OpenPath, a collection of publicly shared pathology images and descriptions. The authors report improved zero-shot classification on four external datasets and demonstrate image and text retrieval.

OpenPath makes use of expert descriptions paired with images shared in public settings. The resulting examples are diverse but differ from a curated slide archive, which makes the external evaluations particularly important. PLIP adapts a pretrained CLIP model and tests whether specialized language improves matching and zero-shot classification on data from other sources. The resulting embeddings relate patches to descriptions and labels for retrieval and downstream adaptation.

</details>

#### UNI (2023) · [Paper](https://arxiv.org/abs/2308.15474) · [Code](https://github.com/mahmoodlab/UNI) · [Weights (gated)](https://huggingface.co/MahmoodLab/UNI) · [Official](https://news.massgeneralbrigham.org/en/mass-general-brigham-researchers-develop-ai-foundation-models-to-advance-pathology)

A self-supervised pathology encoder trained on over 100M tissue patches from more than 100,000 slides.

<details>
<summary>Details</summary>

UNI learns patch representations from unlabeled slides across 20 major tissue types. The study tests resolution changes, few-shot slide classification with class prototypes, and transfer across a large taxonomy of cancer subtypes.

UNI applies self-supervised training to H&E patches from many tissue types, where a single large slide contains far more pixels than an ordinary image model can process. Learned patch descriptors can be pooled for slide tasks or compared with class prototypes in a few-shot setup. The authors test 33 computational pathology tasks and several ways of adapting the model. These results address how broadly the patch encoder transfers while leaving downstream aggregation and validation as separate design choices.

</details>

#### RETFound (2023) · [Paper](https://pubmed.ncbi.nlm.nih.gov/37704728/) · [Code](https://github.com/rmaphoh/RETFound) · [Weights (gated)](https://huggingface.co/YukunZhou/RETFound_mae_natureCFP) · [Official](https://www.moorfields.nhs.uk/about-us/news-and-blogs/news/moorfields-launch-ai-model-to-boost-global-research-into-reducing-blindness)

Self-supervised pretraining on 1.6M retinal images. Adapts to eye disease detection and to predicting systemic conditions such as heart failure.

<details>
<summary>Details</summary>

RETFound uses masked pretraining on unlabeled fundus and OCT images, then adapts to labeled tasks with fewer examples. The study includes external cohorts and examines how results vary with demographics and imaging devices.

The encoder is pretrained to reconstruct masked retinal image content, which lets the large unlabeled corpus supply supervision. The paper adapts checkpoints to a range of retinal and systemic disease prediction tasks and compares the number of labels required with conventional transfer. Results come from different cohorts and imaging devices, and the authors report performance changes under those shifts. That evaluation is especially important because pretraining scale alone cannot guarantee that features transfer reliably to a new site.

</details>

#### RAD-DINO (2024) · [Paper](https://arxiv.org/abs/2401.10815) · [Code](https://huggingface.co/microsoft/rad-dino/tree/main/src/rad_dino) · [Weights](https://huggingface.co/microsoft/rad-dino) · [Official](https://news.microsoft.com/source/features/ai/2-ai-breakthroughs-unlock-new-potential-for-health-and-science/)

A chest X-ray encoder trained on images alone, without radiology reports.

<details>
<summary>Details</summary>

RAD-DINO tests whether self-supervised learning from images alone can recover useful signals omitted by radiology reports. Its frozen X-ray embeddings support diverse downstream tasks and preserve more information about some patient attributes than the language-supervised baselines.

Clinical reports selectively describe findings, leaving some visual aspects of a chest radiograph unsaid. RAD-DINO learns directly from images with self-supervision so those aspects can remain available to downstream heads. The paper compares encoders trained on images alone with encoders supervised by reports in several types of transfer and studies which data and training choices drive the results. Correlations with demographic information illustrate what a feature can retain. They do not by themselves establish whether that information should be used by an application.

</details>

#### CT-CLIP (2024) · [Paper](https://arxiv.org/abs/2403.17834) · [Code](https://github.com/ibrahimethemhamamci/CT-CLIP) · [Weights (gated)](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE/tree/main/models/CT-CLIP-Related)

Aligns 3D chest CT scans with their radiology reports.

<details>
<summary>Details</summary>

CT-CLIP pairs entire CT volumes with reports from CT-RATE. The shared representation supports case retrieval from text queries and zero-shot multi-abnormality classification, and the same image encoder also underpins CT-CHAT.

The CT encoder processes entire volumes so its representation can capture findings distributed across the chest. A text tower consumes reports, and the two branches train on paired studies. At evaluation, users can compare text queries or candidate findings against a study embedding, or retrieve related cases. The paper also attaches a language model for CT-CHAT, which adds a separate generation interface on top of the aligned volume features.

</details>

#### Prov-GigaPath (2024) · [Paper](https://pubmed.ncbi.nlm.nih.gov/38778098/) · [Code](https://github.com/prov-gigapath/prov-gigapath) · [Weights (gated)](https://huggingface.co/prov-gigapath/prov-gigapath) · [Official](https://www.microsoft.com/en-us/research/blog/gigapath-whole-slide-foundation-model-for-digital-pathology/)

A pathology model with separate encoders for tiles and whole slides.

<details>
<summary>Details</summary>

Prov-GigaPath learns a local tile encoder and then models sequences of slide tiles with LongNet. This hierarchy lets a whole-slide embedding incorporate spatial context across gigapixel slides for downstream pathology benchmarks.

The first stage learns tile representations with DINOv2 style self-supervision. A separate LongNet slide encoder receives the extensive tile sequence so it can use information distributed throughout the slide. This division makes it possible to retain local details while representing tissue context at a much larger scale. The Providence corpus is used for pretraining, and the paper evaluates adaptation for tumor subtyping and mutation prediction with task specific validation cohorts.

</details>

#### Merlin (2024) · [Paper](https://arxiv.org/abs/2406.06512) · [Code](https://github.com/StanfordMIMI/Merlin) · [Weights](https://huggingface.co/stanfordmimi/Merlin)

A 3D model for abdominal CT, trained with radiology reports and diagnosis codes.

<details>
<summary>Details</summary>

Merlin combines a volumetric encoder with report alignment and supervision from diagnosis codes. The study tests transfer across institutions and anatomies on tasks that benefit from retaining the full CT volume.

Merlin learns from findings in radiology reports and coded diagnoses associated with the same 3D scans. These signals complement one another because a report describes image evidence while health records provide additional weak labels. The authors use a multistage setup and evaluate transfer across several imaging tasks with examples from outside the main training institution. The central design choice is retaining volumetric structure, which makes the comparison with slice based vision models informative.

</details>

#### Virchow2 (2024) · [Paper](https://arxiv.org/abs/2408.00738) · [Weights (gated)](https://huggingface.co/paige-ai/Virchow2) · [Official](https://www.microsoft.com/en-us/research/blog/large-scale-pathology-foundation-models-show-promise-on-a-variety-of-cancer-related-tasks/)

Pathology encoders trained on 3.1M whole-slide images.

<details>
<summary>Details</summary>

Virchow2 studies data diversity, training tailored to pathology, and model scale together. The family includes large ViTs and a distilled student with 22 million parameters and is evaluated across 12 pathology tile tasks.

The report compares the effects of training on a larger and more diverse slide collection, changing the self-supervised recipe, and increasing encoder size. All three affect which features remain useful across stains and source institutions. The Mini model distills the largest teacher into a smaller checkpoint for use where extraction cost matters. The main evidence comes from tile level tasks, a scope to keep in mind when applying those findings to slide or patient level modeling.

</details>

#### TITAN (2024) · [Paper](https://arxiv.org/abs/2411.19666) · [Code](https://github.com/mahmoodlab/TITAN) · [Weights (gated)](https://huggingface.co/MahmoodLab/TITAN)

Encodes whole-slide pathology images into slide vectors using visual self-supervision and alignment with pathology text.

<details>
<summary>Details</summary>

CONCH v1.5 extracts patch features. TITAN's slide encoder aggregates them using their spatial coordinates and learns from whole slides, region captions and corresponding reports. The released `encode_slide_from_patch_features` method takes patch features, coordinates and the patch spacing at the slide's original resolution.

The authors evaluate frozen slide features with linear and few-shot classification, rare cancer retrieval and cross-modal retrieval. The released checkpoint contains the vision and text encoders used for those tasks.

</details>

#### CT-FM (2025) · [Paper](https://arxiv.org/abs/2501.09001) · [Code](https://github.com/project-lighter/CT-FM) · [Weights](https://huggingface.co/project-lighter/ct_fm_feature_extractor) · [Official](https://project-lighter.github.io/CT-FM/)

Pretrains a 3D CT encoder on 148,000 scans using self-supervised contrastive learning.

<details>
<summary>Details</summary>

CT-FM uses the encoder of a 3D SegResNet. The released `SegResEncoder` returns feature maps at multiple resolutions. Keep the final feature map for spatial analysis or average it across the three spatial axes to get a vector with 512 values.

The paper evaluates the representations for segmentation, triage and retrieval. The project also provides separate weights fine-tuned for segmentation.

</details>

#### MedSigLIP (2025) · [Paper](https://arxiv.org/abs/2507.05201) · [Code](https://github.com/Google-Health/medgemma) · [Weights (gated)](https://huggingface.co/google/medsiglip-448) · [Official](https://research.google/blog/medgemma-our-most-capable-open-models-for-health-ai-development/)

A medical image-text encoder, released with MedGemma.

<details>
<summary>Details</summary>

MedSigLIP adapts SigLIP to medical images and acts as the visual front end for MedGemma. The report separately evaluates the encoder against specialist backbones across multiple medical imaging domains.

The encoder builds on SigLIP and adapts the visual representation to medical imagery. It can be evaluated independently with similarity and classification tasks, or used to feed a decoder in MedGemma. Those evaluations answer different questions because language generation also depends on decoder training and prompting. The report's comparisons across imaging domains establish where the same visual tower can serve several modalities and where a specialized benchmark still needs a separate evaluation.

</details>

### Biology

#### MegaDescriptor (2023) · [Paper](https://arxiv.org/abs/2311.09118) · [Code](https://github.com/WildlifeDatasets/wildlife-datasets) · [Weights](https://huggingface.co/BVRA/MegaDescriptor-L-384) · [Official](https://wildlifedatasets.github.io/wildlife-tools/megadescriptor/)

Matches individual animals across photographs for a wide range of species. Released with the WildlifeDatasets toolkit.

<details>
<summary>Details</summary>

MegaDescriptor learns an embedding for matching individual animals across photographs and species. The accompanying toolkit standardizes datasets and evaluation, and the paper compares the learned descriptor with features from CLIP and DINOv2.

The task is to identify the same animal across photographs despite variation in pose, time, camera, or background. MegaDescriptor is trained for this identity level objective and is evaluated across several species and datasets. WildlifeDatasets provides consistent tools for preparing and splitting these benchmarks, which matters when a dataset contains repeated observations. For a retrieval or monitoring pipeline, the study shows why representing individual markings is a different requirement from classifying the species.

</details>

#### BioCLIP (2023) · [Paper](https://arxiv.org/abs/2311.18803) · [Code](https://github.com/Imageomics/bioclip) · [Weights](https://huggingface.co/imageomics/bioclip) · [Official](https://imageomics.org/bioclip/)

A CLIP model for the tree of life, trained with taxonomic labels.

<details>
<summary>Details</summary>

BioCLIP aligns organism photographs with taxonomic labels from TreeOfLife-10M. Taxonomic supervision helps distinguish visually similar species in zero-shot and few-shot evaluations.

BioCLIP uses names and hierarchical taxonomic descriptions as linguistic supervision for organism images. Related species can share part of the description while keeping distinctions at finer levels. The authors curate a large species focused corpus and compare transfer on several benchmarks using prompts and scarce labels. The resulting representation is particularly useful where a general image encoder may recognize the organism category but miss features that distinguish visually close taxa.

</details>

#### CA-MAE (2024) · [Paper](https://arxiv.org/abs/2404.10242) · [Code](https://github.com/recursionpharma/maes_microscopy) · [Weights](https://huggingface.co/recursionpharma/OpenPhenom) · [Official](https://www.rxrx.ai/phenom)

Masked autoencoding for cell microscopy that accepts any number and order of channels. The linked weights are OpenPhenom, the public ViT-S/16.

<details>
<summary>Details</summary>

CA-MAE adapts masked reconstruction to microscopy inputs with different channel configurations. The paper evaluates transfer from RPI-93M to JUMP-CP, where both the experimental conditions and channel structure differ.

Conventional image backbones often expect exactly three channels in a fixed arrangement. CA-MAE handles microscopy channels flexibly so the same pretrained model can encode assays with different combinations of measurements. Masked pretraining makes it possible to learn from large collections without labels for every biological relationship. Transfer to JUMP-CP evaluates how those features generalize when the acquisition process changes. The paper also compares frozen representations with weakly supervised classifiers.

</details>

#### BioCLIP 2 (2025) · [Paper](https://arxiv.org/abs/2505.23883) · [Code](https://github.com/Imageomics/bioclip-2) · [Weights](https://huggingface.co/imageomics/bioclip-2) · [Official](https://imageomics.org/bioclip-2/)

Scales BioCLIP to 214M images. Its features also capture traits it was not trained on, such as habitat and beak size.

<details>
<summary>Details</summary>

BioCLIP 2 trains with hierarchical taxonomy at much larger scale. The paper probes frozen embeddings for properties outside that objective, including habitat and morphological traits.

The larger corpus increases both the number of observed organisms and the variety of images for related taxa. Training still uses taxonomy, so the downstream probes test information that was absent from the direct prediction targets. The paper studies how trait and habitat information becomes easier to read out as the training data grow. These are properties of embeddings under benchmark evaluation, distinct from any claim that a model can infer ecological context reliably from arbitrary photographs.

</details>

### Earth Observation

Encoders for satellite, radar and other Earth observation data. Google also publishes [precomputed AlphaEarth embeddings](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL) for each year at 10 m resolution.

#### SatMAE (2022) · [Paper](https://arxiv.org/abs/2207.08051) · [Code](https://github.com/sustainlab-group/SatMAE) · [Weights](https://github.com/sustainlab-group/SatMAE#model-weights) · [Official](https://sustainlab-group.github.io/SatMAE/)

Masked autoencoding for temporal and multispectral satellite images.

<details>
<summary>Details</summary>

SatMAE extends masked image modeling with temporal embeddings and separate position encodings for groups of spectral bands. It evaluates whether the resulting features transfer to land-cover classification and segmentation.

SatMAE introduces time and spectral identity into both the masking strategy and the representation. Temporal positions identify observations of the same area across dates, while groups of spectral bands keep differences between sensor channels explicit. The encoder learns from unlabeled satellite measurements before adapting to land cover and segmentation datasets. The experiments test whether preserving the native observational structure helps more than treating satellite inputs as ordinary RGB images.

</details>

#### Scale-MAE (2022) · [Paper](https://arxiv.org/abs/2212.14532) · [Code](https://github.com/bair-climate-initiative/scale-mae) · [Weights](https://github.com/bair-climate-initiative/scale-mae#pretrained-models)

Scales the positional encoding by the ground area an image covers, not by its resolution.

<details>
<summary>Details</summary>

Scale-MAE uses physical ground coverage to encode position and reconstructs both coarse and fine image frequencies. The learned features improve evaluation across input scales, including SpaceNet building segmentation.

The positional encoding uses physical ground sampling information so two scenes with different pixel resolutions can still be compared at meaningful spatial scales. The reconstruction task predicts both large spatial structures and fine texture, making the feature less dependent on one zoom level. The paper evaluates frozen retrieval style classification and transfer to building segmentation at several resolutions. The combination of those tests shows where explicit scale treatment helps beyond a standard masked autoencoder.

</details>

#### RemoteCLIP (2023) · [Paper](https://arxiv.org/abs/2306.11029) · [Code](https://github.com/ChenDelong1999/RemoteCLIP) · [Weights](https://huggingface.co/chendelong/RemoteCLIP)

CLIP for satellite and drone images, trained on box and mask annotations converted into captions.

<details>
<summary>Details</summary>

RemoteCLIP turns heterogeneous aerial annotations into image–text pairs so one contrastive recipe can use several datasets. The paper evaluates cross-modal retrieval, zero-shot scene classification, and object counting.

RemoteCLIP converts bounding boxes and segmentation masks into captions so earlier aerial datasets can be combined into a common contrastive training pool. This creates textual supervision for imagery that rarely arrives with naturally written descriptions. The authors evaluate search, classification, and a data set designed to test counting in remote images. The matched CLIP comparisons help establish the benefit of domain aligned data while retaining the same broad dual encoder interface.

</details>

#### CROMA (2023) · [Paper](https://arxiv.org/abs/2311.00566) · [Code](https://github.com/antofuller/CROMA) · [Weights](https://huggingface.co/antofuller/CROMA)

Combines contrastive and masked learning on aligned radar and optical images.

<details>
<summary>Details</summary>

CROMA aligns radar and optical features with a contrastive loss, then fuses both sensors to reconstruct masked patches. Its experiments include transfer using one sensor and inference on substantially larger scenes than seen in training.

CROMA trains optical and synthetic aperture radar encoders on observations aligned in space and time. A fusion encoder uses both sets of features for masked reconstruction, while contrastive training encourages each branch to remain useful on its own. Position biases enable transfer to larger test images. The evaluation covers linear and nonlinear probes, fine-tuning, clustering, and segmentation, which together measure how well the representations work when only one sensor or a combined view is available.

</details>

#### DOFA (2024) · [Paper](https://arxiv.org/abs/2403.15356) · [Code](https://github.com/zhu-xlab/DOFA) · [Weights](https://huggingface.co/earthflow/DOFA)

One model for many sensors, conditioned on the wavelength of each band.

<details>
<summary>Details</summary>

DOFA generates input weights conditioned on the wavelengths of the available bands. Training across several Earth observation modalities allows one encoder to adapt to new band configurations without a separate backbone for each sensor.

Instead of expecting a fixed number of channels in a fixed order, DOFA conditions the patch projection on the band wavelengths. This lets it share a backbone across sensor families and train on a mixture of observations with different spatial and spectral characteristics. The paper also studies a more efficient continual training variant, DOFA+. Downstream evaluations test both transfer within supported modalities and generalization to new sensor configurations, where a fixed RGB front end would be especially limiting.

</details>

#### Prithvi-EO-2.0 (2024) · [Paper](https://arxiv.org/abs/2412.02732) · [Code](https://github.com/team-odsi/Prithvi-EO-2.0) · [Weights](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-600M) · [Official](https://research.ibm.com/blog/prithvi2-geospatial)

Trained on 4.2M global time series from NASA's Landsat and Sentinel-2 archive.

<details>
<summary>Details</summary>

Prithvi-EO-2.0 adds location and time embeddings to multispectral time-series pretraining at a resolution of 30 meters. The study benchmarks transfer and showcases adaptations for land cover, crops, disaster response, and ecosystem monitoring.

The model learns from harmonized multispectral observations that preserve the order and geographic context of each input sequence. Location and time features help distinguish patterns that look similar in a single frame but occur in different seasons or regions. The paper compares Prithvi generations on GEO-Bench and works with domain experts on mapping and monitoring examples. Results across those applications give more context than a single average score for the whole model family.

</details>

#### AnySat (2024) · [Paper](https://arxiv.org/abs/2412.14123) · [Code](https://github.com/gastruc/AnySat) · [Weights](https://huggingface.co/g-astruc/AnySat) · [Official](https://gastruc.github.io/anysat)

One model for many resolutions, scales and sensors.

<details>
<summary>Details</summary>

AnySat uses scale-adaptive spatial encoders with latent prediction over heterogeneous Earth observation inputs. GeoPlex combines five datasets and 11 sensors to test a single model across different sampling configurations.

AnySat uses input encoders that account for differences in native resolution and geographic scale, then learns to predict in a shared latent space. Joint training exposes the same backbone to several combinations of bands and dates. GeoPlex supplies concrete variation across sensors and locations. The study checks whether this joint training preserves both dense spatial detail and transferable features when the available observations differ from one scene to the next.

</details>

#### Galileo (2025) · [Paper](https://arxiv.org/abs/2502.09356) · [Code](https://github.com/nasaharvest/galileo) · [Weights](https://huggingface.co/nasaharvest/galileo) · [Official](https://www.nasaharvest.org/news/galileo-is-advancing-nasa-harvests-mission-to-safeguard-our-planet)

One model for optical, radar, elevation and weather data, with global and local features.

<details>
<summary>Details</summary>

Galileo learns from masked observations across modalities and time, with objectives targeting both local details and broad context. One checkpoint handles mapping from whole images and pixel time-series tasks across 11 benchmarks.

Galileo treats remote sensing observations as tokens with spatial and temporal structure across modalities. Its masked learning objectives make the encoder infer missing observations and capture signals at several scales. The paper evaluates tasks that range from pixel time series to larger image areas, including settings with different available sensors. This shows why flexibility of inputs should be checked together with output quality when a single backbone is intended for several mapping workflows.

</details>

#### TerraMind (2025) · [Paper](https://arxiv.org/abs/2504.11171) · [Code](https://github.com/IBM/terramind) · [Weights](https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-large) · [Official](https://ibm.github.io/terramind/)

A generative model for Earth observation. It can generate missing modalities and use them as extra input.

<details>
<summary>Details</summary>

TerraMind fuses inputs represented as pixels and tokens and can generate a missing modality from the others. Its Thinking-in-Modalities experiments test whether feeding those generated observations back into the model improves predictions.

TerraMind represents observations at both pixel and token scales, then trains shared components to understand and generate across sensor types. If a useful channel is missing, the model can synthesize an estimate and include it in the prediction pipeline. The paper compares this option with direct prediction on community benchmarks. The experiment measures whether the inferred modality adds task relevant context and should be distinguished from recovering an independently measured observation.

</details>

#### AlphaEarth Foundations (2025) · [Paper](https://arxiv.org/abs/2507.22291) · [Official](https://deepmind.google/blog/alphaearth-foundations-helps-map-our-planet-in-unprecedented-detail/)

Combines many data sources into global, annual embeddings for mapping with few labels.

<details>
<summary>Details</summary>

AlphaEarth Foundations summarizes multiple observation streams as an annual geospatial embedding field. The frozen vectors support mapping from sparse labels, though the paper finds that some tasks remain difficult with only ten examples.

The embedding field combines observations of the same location over time from several sources into compact annual vectors that can be used for mapping. Most users interact with the representation through a small labeled dataset and a downstream classifier or regressor. The paper evaluates several applications without retraining the underlying model and discusses variability in very small label settings. That distinction is important because average improvements can coexist with large uncertainty on individual tasks with few labeled samples.

The [Satellite Embedding V1 dataset](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL) provides annual embeddings with 64 dimensions through Google Earth Engine.

</details>

#### OlmoEarth (2025) · [Paper](https://arxiv.org/abs/2511.13655) · [Code](https://github.com/allenai/olmoearth_pretrain) · [Weights](https://huggingface.co/allenai/OlmoEarth-v1-Base) · [Official](https://allenai.org/blog/olmoearth-models)

An open multimodal model for Earth observation data over space and time, trained with masked modeling in latent space.

<details>
<summary>Details</summary>

OlmoEarth predicts masked representations across space, time, and sensor types. The paper compares frozen embeddings and full fine-tuning separately and releases a platform that uses the encoder for Earth observation workflows.

OlmoEarth models different satellite and map inputs jointly with temporal and spatial masking tailored to the measurement types. The model predicts in latent space so it can learn across signals that differ in resolution or units. The paper compares fixed embeddings and full adaptation on many tasks, including partner applications that differ from research benchmarks. The open platform lets users carry those experiments from labeling and training through inference.

</details>

### Documents

#### Donut (2021) · [Paper](https://arxiv.org/abs/2111.15664) · [Code](https://github.com/clovaai/donut) · [Weights](https://huggingface.co/naver-clova-ix/donut-base)

Reads document images directly with a Swin encoder and a text decoder, without OCR.

<details>
<summary>Details</summary>

Donut generates structured answers directly from the pixels of a document page. Synthetic page generation expands pretraining across layouts and languages, and the paper evaluates parsing, classification, and document QA.

Donut uses a Swin image encoder and an autoregressive decoder that can emit structured sequences for fields and their values. The model is pretrained to read generated pages, then adapted to tasks such as receipt parsing or document question answering. OCR errors are not passed through a separate recognition stage because the decoder reads the features directly. The evaluation compares both throughput and correctness, with the synthetic data generator supporting new languages and layouts.

</details>

#### DiT (2022) · [Paper](https://arxiv.org/abs/2203.02378) · [Code](https://github.com/microsoft/unilm/tree/master/dit) · [Weights](https://huggingface.co/microsoft/dit-base) · [Official](https://www.microsoft.com/en-us/research/articles/dit-self-supervised-pre-training-for-document-image-transformers/)

Document Image Transformer. Applies masked prediction in the style of BEiT to 42M unlabeled page images.

<details>
<summary>Details</summary>

DiT pretrains on unlabeled document images, then uses one vision backbone for document classification, layout analysis, table detection, and text detection. These tests measure transfer across visual tasks that need different levels of page detail.

DiT turns document pages into patch sequences and masks portions of the image before predicting their visual tokens. Pretraining on diverse scanned layouts provides supervision even when transcriptions and structural labels are missing. The backbone can then be adapted to recognition of document types, page elements, or text regions. The paper reports several task specific metrics, which helps distinguish a good page representation from a model specializing in one annotation format.

</details>

#### LayoutLMv3 (2022) · [Paper](https://arxiv.org/abs/2204.08387) · [Code](https://github.com/microsoft/unilm/tree/master/layoutlmv3) · [Weights](https://huggingface.co/microsoft/layoutlmv3-base) · [Official](https://www.microsoft.com/en-us/research/articles/layoutlmv3/)

Masks both words and image patches and learns to align them.

<details>
<summary>Details</summary>

LayoutLMv3 combines masked language and image modeling with an objective that aligns words with image patches. This shared pretraining recipe supports form and receipt understanding that relies on text as well as page classification and layout analysis.

A single multimodal Transformer receives text with layout coordinates and patches from the page image. Pretraining recovers missing words and image tokens and checks whether a word's corresponding image patch is masked. This encourages agreement between textual content and the visual evidence on the page. The paper compares transfer to text centered and image centered tasks, making the available evaluation broader than reading or visual layout detection alone.

</details>

#### Pix2Struct (2022) · [Paper](https://arxiv.org/abs/2210.03347) · [Code](https://github.com/google-research/pix2struct) · [Weights](https://huggingface.co/google/pix2struct-base)

Learns to read web pages by reconstructing simplified HTML from screenshots with parts of the text hidden.

<details>
<summary>Details</summary>

Pix2Struct scales each screenshot to fit as many patches as possible within the encoder's sequence limit while preserving the aspect ratio. A tall phone screen gets more rows and a wide browser window gets more columns. Row and column embeddings locate each patch on the page, so the final encoder states retain the layout.

During transcription training, the authors compared three ways to fit the same number of patches into a sequence. Padding left less room for text, while stretching distorted the characters. Adapting the grid to each image gave the highest exact match accuracy.

</details>

#### ColPali (2024) · [Paper](https://arxiv.org/abs/2407.01449) · [Code](https://github.com/illuin-tech/colpali) · [Adapter](https://huggingface.co/vidore/colpali-v1.3) · [Base model](https://huggingface.co/vidore/colpaligemma-3b-pt-448-base) · [Official](https://huggingface.co/blog/manu/colpali)

Retrieves document pages as images by matching query tokens to patch embeddings.

<details>
<summary>Details</summary>

ColPali indexes document pages using multiple vectors per page and matches them to query tokens at search time. ViDoRe tests this design on pages where charts, tables, or layout carry useful information.

ColPali uses a pretrained visual language model to turn a page image into a set of searchable patch level features. Each query token retrieves its strongest matching page feature, and the combined scores rank pages. This preserves information in diagrams, formatting, and text placement without requiring a text extraction pipeline before indexing. ViDoRe tests realistic retrieval across domains and languages. The index therefore stores multiple vectors per page instead of one pooled descriptor.

</details>

#### DeepEncoder (2025) · [Paper](https://arxiv.org/abs/2510.18234) · [Code](https://github.com/deepseek-ai/DeepSeek-OCR) · [Weights](https://huggingface.co/deepseek-ai/DeepSeek-OCR)

Reduces the number of visual tokens in a document by a factor of 16 before DeepSeek-OCR applies global attention.

<details>
<summary>Details</summary>

DeepEncoder first extracts local features with SAM. For a page at 1024 × 1024 pixels, two convolutions reduce the grid from 4,096 patches to 256 tokens. CLIP then relates distant parts of the page, and its output supplies the visual sequence for the OCR decoder.

Dense pages illustrate the cost of compression. On 28 English pages from Fox with 800 to 900 text tokens each, DeepSeek-OCR achieved 83.8% decoding precision at 512 × 512 pixels with 64 visual tokens. At 640 × 640 pixels with 100 tokens, precision reached 96.8%.

[DeepEncoder V2](https://arxiv.org/abs/2601.20552) keeps the compressor and replaces CLIP with a transformer whose learned queries read the page in sequence. The decoder receives one query output per visual token. Changes to data sampling and layout labels also affect the comparison with the original model. The [code](https://github.com/deepseek-ai/DeepSeek-OCR-2) and [weights](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2) cover the full OCR model.

</details>

#### DAVE (2025) · [Paper](https://arxiv.org/abs/2512.17221)

Combines document encoders trained with different language models so the same visual features can serve several decoders.

<details>
<summary>Details</summary>

DAVE starts by reconstructing masked patches on document pages and screenshots. The authors then train separate copies of the encoder with Granite, Qwen and Phi. They freeze the copies and learn how to merge their weights by matching the resulting patch features to those of the three originals.

For each patch, DAVE concatenates the merged encoder's output with the corresponding vector from a frozen SigLIP 2. Learning the merge coefficients gave a modest gain over averaging the weights equally. Mean scores rose from 62.8 to 63.4 on document tasks and from 67.7 to 68.2 on web tasks.

The authors track the release of model weights in the [DAVE repository](https://github.com/Brandon3964/DAVE#model-weights).

</details>

#### MonkeyOCRv2 (2026) · [Paper](https://arxiv.org/abs/2607.11562) · [Code](https://github.com/Yuliang-Liu/MonkeyOCRv2) · [Weights](https://huggingface.co/zenosai/MonkeyOCRv2-B) · [Official](https://yuliang-liu.github.io/MonkeyOCRv2/)

Compact encoders pretrained from scratch on 113M document samples.

<details>
<summary>Details</summary>

MonkeyOCRv2 studies whether a compact encoder preserves glyphs and page layout. Supervision on individual glyphs improves frozen document QA and reconstruction, while its effect on transcription depends on the decoder paired with the encoder.

The paper separates visual fidelity from the ability of a particular decoder to transcribe text. The encoders learn from page images through text generation and image reconstruction objectives and can later be used with different downstream readers. The glyph supervision study checks whether a targeted signal preserves small character shapes. The outcomes differ by downstream decoder and task, which is useful evidence against treating any one OCR score as a complete measure of the visual backbone.

</details>

## Benchmarks and Analysis

Papers that evaluate, compare or analyze vision encoders.

#### Revisited Oxford and Paris (2018) · [Paper](https://arxiv.org/abs/1803.11285) · [Code](https://github.com/filipradenovic/revisitop) · [Official](https://cmp.felk.cvut.cz/revisitop/)

Landmark retrieval benchmark with corrected labels, three difficulty levels and 1M distractor images.

<details>
<summary>Details</summary>

The revised Oxford and Paris datasets correct ambiguous labels, add harder queries, and provide a large distractor set. The evaluation distinguishes global ranking from local geometric verification and shows the value of combining them.

The paper updates the annotations for two landmark datasets and introduces easy, medium, and hard scoring protocols with additional queries. Adding a million distractors tests retrieval under an index size that exposes false matches hidden by a small gallery. The authors compare local feature pipelines and global learned descriptors at different memory and runtime budgets. The result remains useful for testing how a modern embedding and a geometric re-ranking stage work together.

</details>

#### VTAB (2019) · [Paper](https://arxiv.org/abs/1910.04867) · [Code](https://github.com/google-research/task_adaptation) · [Official](https://google-research.github.io/task_adaptation/)

Measures how well representations transfer to 19 varied tasks with few examples.

<details>
<summary>Details</summary>

VTAB groups 19 tasks into natural, specialized, and structured images and evaluates adaptation under a small label budget. Its comparisons give a broader view of representations than ImageNet transfer alone.

VTAB evaluates how well one pretrained representation adapts to several kinds of data, from natural photographs to specialized medical or satellite images and structured synthetic inputs. Its limited label protocol requires training an adaptation head with relatively little target supervision. The authors use the suite to compare pretraining sources and objectives. Scores aggregated across task families help reveal when a method does well on natural categories but loses on tasks that require geometry, counting, or unfamiliar sensor inputs.

</details>

#### Winoground (2022) · [Paper](https://arxiv.org/abs/2204.03162) · [Official](https://huggingface.co/datasets/facebook/winoground)

Tests whether a model can match two images to two captions that use the same words in a different order.

<details>
<summary>Details</summary>

Winoground pairs two visually distinct images with captions that swap the roles of the same words. Models must get both directions of the match right, and the paper finds that the tested systems rarely do.

Every item includes two images and two captions constructed so that their vocabulary is almost identical. Correct ranking requires resolving the roles and relationships between the depicted objects. The evaluation measures more than one direction of this assignment and provides annotations for analyzing model errors. The paper tests a range of image and text models and finds substantial room for improvement. Its carefully controlled examples make failure interpretable even though the benchmark is smaller than conventional retrieval sets.

</details>

#### ARO (2022) · [Paper](https://arxiv.org/abs/2210.01936) · [Code](https://github.com/mertyg/vision-language-models-are-bows) · [Weights](https://drive.google.com/file/d/1ooVVPxB-tvptgmHlIMMFGV3Cg-IrhbRZ/view)

Tests attributes, relations and word order, and finds that image-text models often treat captions as bags of words.

<details>
<summary>Details</summary>

A caption can name every object in a photograph and still get the scene wrong. ARO tests whether a model can tell which object has a particular attribute, which way a relation runs and whether the order of the words changes the meaning. The authors construct alternatives that preserve much of the vocabulary, making simple word matching a poor guide.

The linked NegCLIP checkpoint comes from fine-tuning CLIP on examples that include misleading captions and visually similar images. The authors show that these examples improve accuracy on compositional tests while preserving retrieval performance. They also find that standard retrieval benchmarks often give models little incentive to attend to word order.

</details>

#### DataComp (2023) · [Paper](https://arxiv.org/abs/2304.14108) · [Code](https://github.com/mlfoundations/datacomp) · [Weights](https://huggingface.co/laion/CLIP-ViT-L-14-DataComp.XL-s13B-b90K) · [Official](https://www.datacomp.ai/)

A benchmark for CLIP training data. The training code is fixed and the resulting models are tested on 38 downstream test sets.

<details>
<summary>Details</summary>

DataComp varies data selection while standardizing CLIP training and evaluation. Its best reported baseline trains ViT-L/14 to 79.2% zero-shot ImageNet and shows how curation can improve an otherwise fixed recipe.

The Common Crawl candidate pool contains billions of potential image and caption pairs, and participants choose which ones to include in training or supply as new data. The benchmark fixes the reference training code and provides multiple compute scales and a broad evaluation suite. This makes it possible to treat data curation as the experimental variable. The results also show why evaluating only the filter's image classification accuracy gives an incomplete picture of what makes a dataset train a better encoder.

</details>

#### Battle of the Backbones (2023) · [Paper](https://arxiv.org/abs/2310.19909) · [Code](https://github.com/hsouri/Battle-of-the-Backbones)

A large comparison of pretrained backbones on classification, detection and other tasks.

<details>
<summary>Details</summary>

Battle of the Backbones compares pretrained models under a common transfer protocol. Large supervised CNNs lead many tasks in the tested pool, while self-supervised models are competitive when backbone design and data scale are matched.

The comparison covers backbone architecture, source data, and training objective across recognition and dense prediction tasks. A shared evaluation procedure makes the mix of pretrained checkpoints easier to compare, while matched subgroups reduce confounds from architecture and dataset size. The study reports that rankings depend on the task and the setting used for adaptation. This is useful for choosing a baseline because the strongest checkpoint in the full pool can reflect access to much more data.

</details>

#### Eyes Wide Shut (2024) · [Paper](https://arxiv.org/abs/2401.06209) · [Code](https://github.com/tsb0601/MMVP) · [Weights](https://huggingface.co/MMVP/MoF_Models) · [Official](https://tsb0601.github.io/mmvp_blog/)

Finds image pairs that CLIP confuses despite clear visual differences and turns them into the MMVP benchmark.

<details>
<summary>Details</summary>

MMVP uses image pairs that are close in CLIP space despite a visible difference. The study links several multimodal errors to the visual encoder and tests adding self-supervised features to recover missed detail.

The authors search for pairs of distinct images that a CLIP encoder places close together and use them to construct questions about the missed visual difference. A language decoder cannot reliably recover details that the visual features collapse, so the benchmark helps isolate failures of perception. The proposed mixture combines language aligned features with self-supervised visual features. Evaluations test whether this gives the downstream model evidence about features such as orientation, color, and object relations.

</details>

#### Prismatic VLMs (2024) · [Paper](https://arxiv.org/abs/2402.07865) · [Code](https://github.com/TRI-ML/prismatic-vlms) · [Weights](https://huggingface.co/TRI-ML/prismatic-vlms)

Compares vision encoders and other design choices for vision-language models.

<details>
<summary>Details</summary>

Prismatic VLMs compares vision features, image preprocessing, language backbone initialization, and training decisions in one framework. The released checkpoints and evaluations help reproduce the comparisons across VLM designs.

The study controls several choices together under a shared training pipeline, including how images are resized and which pretrained encoders are used. It compares language backbones and optimization choices as well, making the interaction between the visual and language sides easier to inspect. The authors release evaluation code and checkpoints so readers can reproduce comparisons within the tested data and compute settings. This context matters when a VLM comparison appears to attribute all gains to its image encoder.

</details>

#### Probe3D (2024) · [Paper](https://arxiv.org/abs/2404.08636) · [Code](https://github.com/mbanani/probe3d)

Probes how well visual foundation models capture 3D structure.

<details>
<summary>Details</summary>

Probe3D tests frozen features for dense geometry and consistency across viewpoints. Probes trained for individual tasks and zero-shot matching provide different evidence about whether a representation preserves 3D structure.

Depth and surface predictions test how much 3D structure can be read out from a fixed representation, while cross-view correspondences test whether features are consistent when the camera moves. The authors use both trained probes and direct matching to avoid relying on a single prediction head. These tests reveal differences between encoders that can appear similar on image classification. The paper examines what the observations imply for reusing pretrained features in reconstruction and other geometric tasks.

</details>

#### The Platonic Representation Hypothesis (2024) · [Paper](https://arxiv.org/abs/2405.07987) · [Code](https://github.com/minyoungg/platonic-rep) · [Official](https://phillipi.github.io/prh/)

Argues that vision and language models converge to similar representations as they grow.

<details>
<summary>Details</summary>

The authors measure whether different models organize examples into similar neighborhoods. Agreement increases with model scale and performance in their experiments, including cross-modal comparisons, motivating a hypothesis about convergence in representation space.

The study compares representations through neighborhoods, asking whether models consider the same examples similar even if their embedding coordinates differ. It reports increased alignment for larger and stronger models, including across text and images paired to describe the same data. The authors discuss possible explanations for this convergence. The evidence is an empirical trend under the sampled models and similarity metrics. The hypothesis concerns the structure of the learned neighborhoods.

</details>

#### Cambrian-1 (2024) · [Paper](https://arxiv.org/abs/2406.16860) · [Code](https://github.com/cambrian-mllm/cambrian) · [Weights](https://huggingface.co/nyu-visionx/cambrian-8b) · [Official](https://cambrian-mllm.github.io/)

Compares more than 20 vision encoders inside multimodal language models.

<details>
<summary>Details</summary>

Cambrian-1 evaluates more than 20 backbones in a shared multimodal pipeline and introduces a benchmark focused on visual capability. Its spatial connector combines fine spatial features while controlling the number of input tokens for the language model.

Cambrian-1 connects frozen and adapted visual backbones to comparable language model setups to measure the features they contribute to multimodal perception. Its connector aggregates multiple spatial feature grids while restricting the number of visual tokens. The paper also adds CV-Bench to emphasize perceptual abilities such as spatial relations and geometry. The resulting comparisons clarify when changing the visual input representation helps and when the evaluation is measuring reasoning or language behavior elsewhere in the system.

</details>

#### Eagle (2024) · [Paper](https://arxiv.org/abs/2408.15998) · [Code](https://github.com/NVlabs/Eagle/tree/main/Eagle) · [Weights](https://huggingface.co/NVEagle/Eagle-X5-7B)

Finds that simply concatenating tokens from several vision encoders works as well as more complex mixing.

<details>
<summary>Details</summary>

Eagle compares fusion strategies and resolutions for multiple visual experts. Token concatenation offers a strong baseline in the study, and pre-alignment helps experts trained for visual tasks contribute usable features before joint instruction tuning.

Eagle studies how to combine expert backbones, which can differ in pretraining task, feature resolution, and token representation. The experiments compare fusion approaches and find that a direct combination of features retains much of the available benefit in the tested setting. Pre-alignment adapts vision focused outputs before the full VLM is tuned. Results on high resolution and text rich tasks show why multiple visual representations can help, while each new encoder also adds inference cost.

</details>

#### MIEB (2025) · [Paper](https://arxiv.org/abs/2504.10471) · [Code](https://github.com/embeddings-benchmark/mteb) · [Official](https://huggingface.co/blog/isaacchung/introducing-mieb)

Benchmarks 50 image and image-text embedding models on 130 tasks in 38 languages.

<details>
<summary>Details</summary>

MIEB compares image and multimodal embeddings across 130 tasks, separating capabilities that a single aggregate score can obscure. The authors find strengths in visual text representation and shortcomings on interleaved inputs and confounded matching.

MIEB brings together retrieval, classification, and other embedding tasks in many languages and input combinations. It evaluates embeddings as reusable representations and identifies cases where text inside images is encoded well or irrelevant matching cues cause errors. The authors also compare benchmark rankings with performance after connecting encoders to language models. This provides an inexpensive predictor of downstream potential, with the task breakdown remaining important for applications that depend on one specialized capability.

</details>

#### RAE (2025) · [Paper](https://arxiv.org/abs/2510.11690) · [Code](https://github.com/bytetriper/RAE) · [Weights](https://huggingface.co/nyu-visionx/RAE-collections) · [Official](https://rae-dit.github.io/)

Replaces the VAE in diffusion transformers with frozen encoders such as DINO and SigLIP.

<details>
<summary>Details</summary>

RAE attaches a trained image decoder to a frozen representation encoder and runs diffusion in that encoder's feature space. A wide diffusion head addresses latents with more dimensions and improves ImageNet generation in the reported experiments.

In a representation autoencoder, the pretrained vision backbone remains fixed and a learned decoder reconstructs pixels from its tokens. The diffusion Transformer learns to generate in that same feature space. The authors analyze why high dimensional semantic latents require changes to the diffusion setup and compare several visual pretraining objectives. Image reconstruction and generated sample quality are measured separately. That distinction shows whether the encoder preserves detailed appearance as well as useful semantic structure.

</details>

#### MMEB-V3 (2026) · [Paper](https://arxiv.org/abs/2604.23321) · [Code](https://github.com/TIGER-AI-Lab/VLM2Vec#mmeb-v3-evaluation) · [Official](https://huggingface.co/spaces/TIGER-Lab/MMEB-Leaderboard)

Benchmarks embeddings across text, images, video, audio and agent tasks.

<details>
<summary>Details</summary>

MMEB-V3 probes whether embeddings retrieve the requested modality as well as the right content. The study finds asymmetric retrieval across modalities and shows that prompt instructions alone often fail to correct the bias.

MMEB-V3 uses text, image, video, and audio queries and includes scenarios motivated by agents that must retrieve prior observations or tools. Its analysis separates getting the target modality right from finding a relevant item within that modality. The paper finds that some query formats dominate cross-modal rankings, creating asymmetries when search direction is reversed. Prompting can shift an embedding without solving that mismatch, so evaluation must include the directions a real application will use.

</details>

#### Scaling Laws for Encoder-Free Pretraining (2026) · [Paper](https://arxiv.org/abs/2609.35457)

Compares scaling laws for multimodal models with and without a pretrained vision encoder.

<details>
<summary>Details</summary>

The authors fit separate curves relating compute to loss for text and multimodal objectives. Encoder-free models trail on multimodal loss at tested budgets, but the fitted curves predict a crossover around 10²² FLOPs.

The study holds key training choices comparable and varies compute and capacity allocation for encoder based and encoder free VLMs. It observes that the language backbone takes on more visual computation in early layers when no separate vision tower is used. The predicted crossover is obtained from fitted laws, distinct from a directly observed win at that compute level. The practical outcome is an estimate of where these architectures may become competitive and what changes in processing accompany that shift.

</details>

#### RAVEL (2026) · [Paper](https://arxiv.org/abs/2610.05413) · [Code](https://github.com/JuntaoTang/MLLM-VisionEncoder-Eval) · [Weights](https://huggingface.co/336labs/VisionEncoder-to-MLLM-ModelZoo)

Predicts how well an encoder will work in a multimodal model without training one.

<details>
<summary>Details</summary>

RAVEL whitens visual and text features and scores how patch sets align with paired representations from the language model. The study validates its rankings against 210 trained multimodal configurations without training a new bridge for each prediction.

RAVEL estimates whether the language features of a paired caption are compatible with the set of visual patch features. Whitening makes the comparison less dependent on dominant feature dimensions, and patch set matching retains more spatial evidence than evaluating a single pooled image vector. A large suite of trained VLMs provides the ground truth for the ranking tests. The method is designed for screening encoder options before committing to expensive model training.

</details>

#### Unbundling Multimodal Vision Encoding (2026) · [Paper](https://arxiv.org/abs/2611.17334) · [Official](https://unbundling.github.io/)

Separates the effects of pretraining, extra capacity and placement of the vision encoder.

<details>
<summary>Details</summary>

The controlled experiments isolate separate vision pretraining, extra visual capacity, and where visual processing occurs. Early modules dedicated to visual tokens inside the shared backbone match pre-fusion encoders in the study and can reduce time to first token.

The paper treats a visual prior, dedicated capacity, and placement as independent choices so it can vary them under controlled training conditions. A visual module can begin from scratch and still give a multimodal backbone useful additional capacity. Moving that capacity into early layers with multimodal fusion can deliver comparable visual understanding in the reported settings while reducing prefilling overhead. The experiments suggest placing dedicated visual capacity early in a jointly trained multimodal backbone.

</details>

## Libraries

- [timm](https://github.com/huggingface/pytorch-image-models) - PyTorch backbones with pretrained weights and a common feature extraction API.
- [Torchvision](https://docs.pytorch.org/vision/stable/feature_extraction.html) - Returns intermediate feature maps from selected layers with `create_feature_extractor`.
- [Transformers](https://github.com/huggingface/transformers) - Loads many of the encoders above through one API.
- [OpenCLIP](https://github.com/mlfoundations/open_clip) - Training and inference for models that use the CLIP objective.
- [Big Vision](https://github.com/google-research/big_vision) - Google's JAX codebase behind SigLIP, LiT and CapPa.
- [LightlySSL](https://github.com/lightly-ai/lightly) - Building blocks for self-supervised learning on images.
- [LightlyTrain](https://github.com/lightly-ai/lightly-train) - Pretraining, distillation and fine-tuning on your own images.
- [solo-learn](https://github.com/vturrisi/solo-learn) - Self-supervised methods implemented in PyTorch Lightning.
- [CLIP Benchmark](https://github.com/LAION-AI/CLIP_benchmark) - Evaluates models based on CLIP on standard zero-shot and retrieval tasks.
- [Sentence Transformers](https://github.com/huggingface/sentence-transformers) - Computes and fine-tunes text and multimodal embeddings for search.
- [Kornia](https://kornia.readthedocs.io/en/stable/feature.local_features.html) - Extracts keypoints and local descriptors with models such as DISK and DeDoDe.
- [hloc](https://github.com/cvg/Hierarchical-Localization) - Visual localization that combines image retrieval with local feature matching.
- [TorchGeo](https://github.com/torchgeo/torchgeo) - Datasets, transforms and pretrained models for satellite and other geospatial data.
- [TRIDENT](https://github.com/mahmoodlab/TRIDENT) - Runs pathology encoders over whole-slide images, from tissue segmentation to patch and slide features.

## Related Lists

- [Awesome VLM Architectures](https://github.com/gokayfem/awesome-vlm-architectures) - Vision-language models with architecture diagrams.
- [Awesome CLIP](https://github.com/yzhuoning/Awesome-CLIP) - Research built on CLIP.
- [Awesome MIM](https://github.com/Lupin1998/Awesome-MIM) - Masked image modeling papers.
- [Awesome Self-Supervised Learning](https://github.com/jason718/awesome-self-supervised-learning) - Self-supervised learning papers for vision, robotics, language, speech and graphs.
- [VLM Survey](https://github.com/jingyi0000/VLM_survey) - Papers on vision-language models for classification, detection and segmentation.
- [Awesome Remote Sensing Foundation Models](https://github.com/Jack-bo1220/Awesome-Remote-Sensing-Foundation-Models) - Papers, datasets, benchmarks and weights for Earth observation models.

## Contributing

Additions and corrections are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for details. Each linked project has its own license.

[Back to contents](#contents)
