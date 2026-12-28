# Awesome Vision Encoders [![Awesome](https://awesome.re/badge.svg)](https://awesome.re)

A curated list of vision encoders, from CLIP and SigLIP to DINOv3 and V-JEPA 2 with papers, code and weights. These models turn images and video into vectors for search, segmentation, robotics and vision language models.

[251 papers in CSV](catalog.csv) · [Contribute](#contributing)

<picture>
  <source media="(max-width: 680px)" srcset="assets/encoder-mobile.png">
  <img src="assets/encoder.png" alt="DINOv2-S/14 encodes a cat photo into one 384-value image vector for search and 1,176 patch vectors for matching regions. Both eyes light up on the patch similarity map.">
</picture>

Features from DINOv2-S/14 for one photo. The bars are the first 32 values of the image vector, and the map shows how similar each patch is to the marked one. Both eyes score high. [Photo credit](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea)

## Contents

- [Timeline](#timeline)
- [Language-Supervised Encoders](#language-supervised-encoders)
- [Self-Supervised Encoders](#self-supervised-encoders) · [Contrastive and self-distillation](#contrastive-and-self-distillation) · [Masked and predictive](#masked-and-predictive)
- [Multi-Teacher Encoders](#multi-teacher-encoders)
- [Backbone Architectures](#backbone-architectures) · [Efficient and on-device](#efficient-and-on-device)
- [Spatial and Video Encoders](#spatial-and-video-encoders) · [Video](#video-encoders) · [Feature upsampling](#feature-upsampling)
- [Retrieval and Matching](#retrieval-and-matching) · [Local features](#local-features) · [Multimodal retrieval](#multimodal-retrieval)
- [Encoders Built for Vision-Language Models](#encoders-built-for-vision-language-models)
- [Domain-Specific Encoders](#domain-specific-encoders) · [Robotics](#robotics) · [Medicine](#medicine) · [Earth observation](#earth-observation) · [Biology](#biology) · [Documents](#documents)
- [Benchmarks and Analysis](#benchmarks-and-analysis)
- [Libraries](#libraries)

## Timeline

<picture>
  <source media="(max-width: 680px)" srcset="assets/timeline-mobile.svg">
  <img src="assets/timeline.svg" alt="Selected encoders from 2019 to 2026 grouped by language supervision, self-supervision, distillation, geometry, video and retrieval.">
</picture>

Each section is in chronological order. Code marked **archived** is in a read-only repository. Weights marked **gated** require accepting terms or requesting access.

## Language-Supervised Encoders

Encoders trained on image-text pairs. Contrastive models can be queried with text. Some captioning models cannot, because they come without a text encoder.

#### ALIGN (2021) <sub>[![Paper]](https://arxiv.org/abs/2102.05918)</sub>

A dual encoder trained on over 1B noisy alt-text pairs. Shows that scale can make up for the noise.

#### CLIP (2021) <sub>[![Paper]](https://arxiv.org/abs/2103.00020) [![Code]](https://github.com/openai/CLIP) [![Weights]](https://huggingface.co/openai/clip-vit-large-patch14)</sub>

Trains image and text encoders together on 400M web pairs. Can classify images zero-shot from text prompts.

#### DeCLIP (2021) <sub>[![Paper]](https://arxiv.org/abs/2110.05208) [![Code]](https://github.com/Sense-GVT/DeCLIP) [![Weights on GitHub]](https://github.com/Sense-GVT/DeCLIP#declip-model-zoo)</sub>

Adds self-supervision and nearest-neighbor supervision to train CLIP on less data.

#### FILIP (2021) <sub>[![Paper]](https://arxiv.org/abs/2111.07783)</sub>

Matches image patches to text tokens instead of comparing two global vectors.

#### LiT (2021) <sub>[![Paper]](https://arxiv.org/abs/2111.07991) [![Code]](https://github.com/google-research/big_vision) [![Weights on GitHub]](https://github.com/google-research/vision_transformer#lit-models)</sub>

Keeps a pretrained image encoder frozen and trains only the text encoder.

#### BASIC (2021) <sub>[![Paper]](https://arxiv.org/abs/2111.10050)</sub>

Scales data, model size and batch size together for contrastive training.

#### SLIP (2021) <sub>[![Paper]](https://arxiv.org/abs/2112.12750) [![Archived code]](https://github.com/facebookresearch/SLIP) [![Weights on GitHub]](https://github.com/facebookresearch/SLIP#results-and-pre-trained-models)</sub>

Combines CLIP training with a self-supervised image loss.

#### BLIP (2022) <sub>[![Paper]](https://arxiv.org/abs/2201.12086) [![Archived code]](https://github.com/salesforce/BLIP) [![Weights]](https://huggingface.co/Salesforce/blip-itm-base-coco)</sub>

Generates captions for web images, filters out the noisy ones and trains one model for retrieval and captioning.

#### CoCa (2022) <sub>[![Paper]](https://arxiv.org/abs/2205.01917)</sub>

An image-text encoder-decoder trained with contrastive and captioning losses together.

#### FLIP (2022) <sub>[![Paper]](https://arxiv.org/abs/2212.00794) [![Archived code]](https://github.com/facebookresearch/flip) [![Weights on GitHub]](https://github.com/facebookresearch/flip#results-and-pre-trained-flip-models)</sub>

Speeds up CLIP training by removing a large share of the image patches.

#### OpenCLIP (2022) <sub>[![Paper]](https://arxiv.org/abs/2212.07143) [![Code]](https://github.com/mlfoundations/open_clip) [![Weights]](https://huggingface.co/laion/CLIP-ViT-bigG-14-laion2B-39B-b160k)</sub>

Reproducible scaling laws for CLIP, measured on public LAION data.

#### SigLIP (2023) <sub>[![Paper]](https://arxiv.org/abs/2303.15343) [![Code]](https://github.com/google-research/big_vision) [![Weights]](https://huggingface.co/google/siglip-so400m-patch14-384)</sub>

Replaces CLIP's softmax loss with a pairwise sigmoid loss that also works well at small batch sizes.

#### EVA-CLIP (2023) <sub>[![Paper]](https://arxiv.org/abs/2303.15389) [![Code]](https://github.com/baaivision/EVA) [![Weights]](https://huggingface.co/QuanSun/EVA-CLIP)</sub>

Better initialization, optimization and augmentation for training large CLIP models.

#### ImageBind (2023) <sub>[![Paper]](https://arxiv.org/abs/2305.05665) [![Code]](https://github.com/facebookresearch/ImageBind) [![Weights on GitHub]](https://github.com/facebookresearch/ImageBind#imagebind-model)</sub>

One embedding space for images, text, audio, depth, thermal and IMU data. Every training pair includes an image or video.

#### CLIPA (2023) <sub>[![Paper]](https://arxiv.org/abs/2305.07017) [![Code]](https://github.com/UCSC-VLAA/CLIPA) [![Weights on GitHub]](https://github.com/UCSC-VLAA/CLIPA/tree/master/clipa_torch#model-weights)</sub>

Finds that the larger the encoder, the shorter the image and text sequences it can be trained on.

#### CapPa (2023) <sub>[![Paper]](https://arxiv.org/abs/2306.07915) [![Code]](https://github.com/google-research/big_vision)</sub>

Pretrains by captioning alone and performs on par with contrastive training.

#### CLIPA-v2 (2023) <sub>[![Paper]](https://arxiv.org/abs/2306.15658) [![Code]](https://github.com/UCSC-VLAA/CLIPA) [![Weights]](https://huggingface.co/UCSC-VLAA/ViT-H-14-CLIPA-336-datacomp1B)</sub>

Extends short-sequence training to fine-tuning and scales the recipe to ViT-H/14.

#### MetaCLIP (2023) <sub>[![Paper]](https://arxiv.org/abs/2309.16671) [![Code]](https://github.com/facebookresearch/MetaCLIP) [![Weights]](https://huggingface.co/facebook/metaclip-h14-fullcc2.5b)</sub>

Works out how CLIP's training data was curated and publishes the method.

#### DFN (2023) <sub>[![Paper]](https://arxiv.org/abs/2309.17425) [![Weights]](https://huggingface.co/apple/DFN5B-CLIP-ViT-H-14-378)</sub>

Trains a separate network to filter the data used for CLIP.

#### SILC (2023) <sub>[![Paper]](https://arxiv.org/abs/2310.13355)</sub>

Adds local-to-global self-distillation to CLIP for better dense features.

#### EVA-CLIP-18B (2024) <sub>[![Paper]](https://arxiv.org/abs/2402.04252) [![Code]](https://github.com/baaivision/EVA) [![Weights]](https://huggingface.co/BAAI/EVA-CLIP-18B)</sub>

Scales an open CLIP model to 18B parameters.

#### Long-CLIP (2024) <sub>[![Paper]](https://arxiv.org/abs/2403.15378) [![Code]](https://github.com/beichenzbc/Long-CLIP) [![Weights]](https://huggingface.co/BeichenZhang/LongCLIP-L)</sub>

Raises CLIP's 77-token text limit to support long captions.

#### LocCa (2024) <sub>[![Paper]](https://arxiv.org/abs/2403.19596)</sub>

Captioning pretraining that also predicts bounding box coordinates.

#### ViTamin (2024) <sub>[![Paper]](https://arxiv.org/abs/2404.02132) [![Code]](https://github.com/Beckschen/ViTamin) [![Weights]](https://huggingface.co/jienengchen/ViTamin-XL-384px)</sub>

A hybrid convolution-transformer backbone designed for vision-language training.

#### CLOC (2024) <sub>[![Paper]](https://arxiv.org/abs/2410.02746)</sub>

Adds a region-text contrastive loss to CLIP for better localization.

#### TIPS (2024) <sub>[![Paper]](https://arxiv.org/abs/2410.16512) [![Code]](https://github.com/google-deepmind/tips) [![Weights]](https://huggingface.co/google/tipsv1-g14)</sub>

Combines image-text training with masked image modeling for spatially aware features.

#### SuperClass (2024) <sub>[![Paper]](https://arxiv.org/abs/2411.03313) [![Code]](https://github.com/x-cls/superclass)</sub>

Uses caption tokens directly as classification labels and needs no text encoder.

#### LLM2CLIP (2024) <sub>[![Paper]](https://arxiv.org/abs/2411.04997) [![Code]](https://github.com/microsoft/LLM2CLIP) [![Weights]](https://huggingface.co/microsoft/LLM2CLIP-Openai-L-14-336)</sub>

Pairs CLIP's vision encoder with a language model adapted to produce text embeddings. Handles longer, more complex captions.

#### AIMv2 (2024) <sub>[![Paper]](https://arxiv.org/abs/2411.14402) [![Code]](https://github.com/apple-aiml-research/ml-aim) [![Weights]](https://huggingface.co/apple/aimv2-large-patch14-224)</sub>

Pairs the encoder with an autoregressive decoder that generates image patches and text tokens.

#### CLIPS (2024) <sub>[![Paper]](https://arxiv.org/abs/2411.16828) [![Code]](https://github.com/UCSC-VLAA/CLIPS) [![Weights]](https://huggingface.co/UCSC-VLAA/ViT-H-14-CLIPS-224-Recap-DataComp-1B)</sub>

Trains on synthetic captions. Using only part of each caption works better than the full text.

#### dino.txt (2024) <sub>[![Paper]](https://arxiv.org/abs/2412.16334) [![Code]](https://github.com/facebookresearch/dinov2) [![Weights on GitHub]](https://github.com/facebookresearch/dinov2#pretrained-heads---zero-shot-tasks-with-dinotxt)</sub>

Trains a text encoder to match frozen DINOv2 features at both image and patch level.

#### SigLIP 2 (2025) <sub>[![Paper]](https://arxiv.org/abs/2502.14786) [![Code]](https://github.com/google-research/big_vision) [![Weights]](https://huggingface.co/google/siglip2-so400m-patch14-384)</sub>

Adds captioning, self-distillation, masked prediction and multilingual data to SigLIP. NaFlex variants keep the native aspect ratio.

#### TULIP (2025) <sub>[![Paper]](https://arxiv.org/abs/2503.15485) [![Code]](https://github.com/tulip-berkeley/open_clip) [![Weights on GitHub]](https://github.com/tulip-berkeley/open_clip#model-checkpoints)</sub>

A drop-in CLIP replacement trained with extra image-image, text-text and reconstruction losses.

#### Perception Encoder (2025) <sub>[![Paper]](https://arxiv.org/abs/2504.13181) [![Code]](https://github.com/facebookresearch/perception_models) [![Weights]](https://huggingface.co/facebook/PE-Core-L14-336)</sub>

Shows that the best features of a contrastive model are in its intermediate layers. Comes with versions tuned for language models and dense prediction.

#### OpenVision (2025) <sub>[![Paper]](https://arxiv.org/abs/2505.04601) [![Code]](https://github.com/UCSC-VLAA/OpenVision) [![Weights]](https://huggingface.co/UCSC-VLAA/openvision-vit-large-patch14-224)</sub>

Fully open encoders in sizes from 5.9M to 632M parameters.

#### FG-CLIP (2025) <sub>[![Paper]](https://arxiv.org/abs/2505.05071) [![Code]](https://github.com/360CVGroup/FG-CLIP) [![Weights]](https://huggingface.co/qihoo360/fg-clip-large)</sub>

Trains on long captions, region annotations and hard negatives for fine-grained alignment.

#### MetaCLIP 2 (2025) <sub>[![Paper]](https://arxiv.org/abs/2507.22062) [![Code]](https://github.com/facebookresearch/MetaCLIP) [![Weights]](https://huggingface.co/facebook/metaclip-2-worldwide-giant)</sub>

Trains CLIP from scratch on web data in many languages without losing accuracy in English.

#### OpenVision 2 (2025) <sub>[![Paper]](https://arxiv.org/abs/2509.01644) [![Code]](https://github.com/UCSC-VLAA/OpenVision) [![Weights]](https://huggingface.co/UCSC-VLAA/openvision2-vit-large-patch14-224-vision-only)</sub>

Drops the text encoder and contrastive loss and trains with captioning only.

#### FG-CLIP 2 (2025) <sub>[![Paper]](https://arxiv.org/abs/2510.10921) [![Code]](https://github.com/360CVGroup/FG-CLIP) [![Weights]](https://huggingface.co/qihoo360/fg-clip2-base)</sub>

A bilingual English and Chinese model for fine-grained alignment.

#### OpenVision 3 (2026) <sub>[![Paper]](https://arxiv.org/abs/2601.15369) [![Code]](https://github.com/UCSC-VLAA/OpenVision) [![Weights]](https://huggingface.co/UCSC-VLAA/openvision3-vit-large-patch2-32)</sub>

Trains a ViT on VAE latents with reconstruction, captioning and contrastive losses, for both understanding and generation.

#### TIPSv2 (2026) <sub>[![Paper]](https://arxiv.org/abs/2604.12012) [![Code]](https://github.com/google-deepmind/tips) [![Weights]](https://huggingface.co/google/tipsv2-b14)</sub>

Uses patch-level distillation and a modified iBOT loss to align patches with text.

#### GenLIP (2026) <sub>[![Paper]](https://arxiv.org/abs/2605.00809) [![Code]](https://github.com/YanFangCS/GenLIP) [![Weights]](https://huggingface.co/YanFang/GenLIP-So16-224)</sub>

Trains a ViT to predict caption tokens directly, without a contrastive loss or a separate text decoder.

#### LeVLJEPA (2026) <sub>[![Paper]](https://arxiv.org/abs/2607.00784) [![Code]](https://github.com/MLO-lab/LeVLJEPA) [![Weights]](https://huggingface.co/lukaskuhn/LeVLJEPA-ViT-B-DataComp-200k)</sub>

Vision-language pretraining by cross-modal prediction, without negative pairs.

#### Clipstral (2026) <sub>[![Paper]](https://arxiv.org/abs/2611.40240) [![Code]](https://github.com/mistral/mistral-multimodal-embed) [![Weights]](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B)</sub>

A 1.2B dual encoder for images, video and multilingual text at native resolution. Released as Mistral Multimodal Embed 1B.

#### SdLIP (2026) <sub>[![Paper]](https://arxiv.org/abs/2612.02243) [![Code]](https://github.com/hku-sail/SdLIP) [![Weights]](https://huggingface.co/almoonysl/SdLIP-300M-256px-pretrain)</sub>

Aligns a small set of extra tokens with captions and keeps the patch tokens for spatial detail.

## Self-Supervised Encoders

Encoders trained without captions or labels. Their patch features work well for segmentation, depth estimation and matching.

### Contrastive and Self-Distillation

#### MoCo (2019) <sub>[![Paper]](https://arxiv.org/abs/1911.05722) [![Archived code]](https://github.com/facebookresearch/moco/tree/132aea9da9bb995a411c915c0420be3db62052f3) [![Weights on GitHub]](https://github.com/facebookresearch/moco/tree/132aea9da9bb995a411c915c0420be3db62052f3#models)</sub>

Contrastive learning with a momentum encoder and a queue of negatives.

#### SimCLR (2020) <sub>[![Paper]](https://arxiv.org/abs/2002.05709) [![Archived code]](https://github.com/google-research/simclr)</sub>

A simple contrastive framework built on strong augmentation and a projection head.

#### BYOL (2020) <sub>[![Paper]](https://arxiv.org/abs/2006.07733) [![Code]](https://github.com/google-deepmind/deepmind-research/tree/master/byol) [![Weights on GitHub]](https://github.com/google-deepmind/deepmind-research/tree/master/byol#pretraining)</sub>

Predicts the features of a slowly updated copy of the network, without negative pairs.

#### SwAV (2020) <sub>[![Paper]](https://arxiv.org/abs/2006.09882) [![Archived code]](https://github.com/facebookresearch/swav) [![Weights on GitHub]](https://github.com/facebookresearch/swav#model-zoo)</sub>

Predicts the cluster assignment of one view from another. Introduced multi-crop augmentation.

#### SimSiam (2020) <sub>[![Paper]](https://arxiv.org/abs/2011.10566) [![Archived code]](https://github.com/facebookresearch/simsiam) [![Weights on GitHub]](https://github.com/facebookresearch/simsiam#models-and-logs)</sub>

A Siamese network without negative pairs, large batches or a momentum encoder. A stop-gradient prevents collapse.

#### Barlow Twins (2021) <sub>[![Paper]](https://arxiv.org/abs/2103.03230) [![Archived code]](https://github.com/facebookresearch/barlowtwins) [![Weights on GitHub]](https://github.com/facebookresearch/barlowtwins#pretrained-model)</sub>

Avoids collapse by reducing redundancy between embedding dimensions.

#### MoCo v3 (2021) <sub>[![Paper]](https://arxiv.org/abs/2104.02057) [![Archived code]](https://github.com/facebookresearch/moco-v3) [![Weights on GitHub]](https://github.com/facebookresearch/moco-v3/blob/main/CONFIG.md)</sub>

Studies training instability in self-supervised ViTs and how to reduce it.

#### DINO (2021) <sub>[![Paper]](https://arxiv.org/abs/2104.14294) [![Archived code]](https://github.com/facebookresearch/dino) [![Weights]](https://huggingface.co/facebook/dino-vitb16)</sub>

Self-distillation with no labels. Its attention maps reveal object boundaries.

#### VICReg (2021) <sub>[![Paper]](https://arxiv.org/abs/2105.04906) [![Archived code]](https://github.com/facebookresearch/vicreg) [![Weights on GitHub]](https://github.com/facebookresearch/vicreg#pre-trained-models)</sub>

A loss with separate variance, invariance and covariance terms that prevents collapse.

#### DINOv2 (2023) <sub>[![Paper]](https://arxiv.org/abs/2304.07193) [![Code]](https://github.com/facebookresearch/dinov2) [![Weights]](https://huggingface.co/facebook/dinov2-giant)</sub>

General-purpose features trained on 142M curated images.

#### Registers (2023) <sub>[![Paper]](https://arxiv.org/abs/2309.16588) [![Code]](https://github.com/facebookresearch/dinov2) [![Weights]](https://huggingface.co/facebook/dinov2-with-registers-giant)</sub>

Adds extra input tokens that remove artifacts from ViT feature maps.

#### Test-Time Registers (2025) <sub>[![Paper]](https://arxiv.org/abs/2506.08010) [![Code]](https://github.com/nickjiang2378/test-time-registers) [![Weights]](https://huggingface.co/amildravid4292/clip-vitb16-test-time-registers)</sub>

Removes feature map artifacts from existing ViTs without retraining.

#### Franca (2025) <sub>[![Paper]](https://arxiv.org/abs/2507.14137) [![Code]](https://github.com/valeoai/Franca) [![Weights on GitHub]](https://github.com/valeoai/Franca#pretrained-models)</sub>

Fully open data, code and weights, with a clustering head built on nested Matryoshka representations.

#### DINOv3 (2025) <sub>[![Paper]](https://arxiv.org/abs/2508.10104) [![Code]](https://github.com/facebookresearch/dinov3) [![Gated weights]](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)</sub>

Scales self-supervised training to 7B parameters. Gram anchoring keeps dense features from degrading during long training.

#### JEM (2026) <sub>[![Paper]](https://arxiv.org/abs/2610.10013)</sub>

Aligns matching patch features across views, with an objective derived from information theory.

### Masked and Predictive

#### BEiT (2021) <sub>[![Paper]](https://arxiv.org/abs/2106.08254) [![Code]](https://github.com/microsoft/unilm) [![Weights]](https://huggingface.co/microsoft/beit-base-patch16-224-pt22k)</sub>

Predicts discrete visual tokens for masked patches, in the style of BERT.

#### MAE (2021) <sub>[![Paper]](https://arxiv.org/abs/2111.06377) [![Archived code]](https://github.com/facebookresearch/mae) [![Weights]](https://huggingface.co/facebook/vit-mae-base)</sub>

Masks 75% of the image and reconstructs the pixels with a light decoder.

#### iBOT (2021) <sub>[![Paper]](https://arxiv.org/abs/2111.07832) [![Archived code]](https://github.com/bytedance/ibot) [![Weights on GitHub]](https://github.com/bytedance/ibot#pre-trained-models)</sub>

Masked image modeling with self-distillation and a tokenizer learned online.

#### SimMIM (2021) <sub>[![Paper]](https://arxiv.org/abs/2111.09886) [![Archived code]](https://github.com/microsoft/SimMIM) [![Weights]](https://huggingface.co/microsoft/swin-base-simmim-window6-192)</sub>

Masked image modeling reduced to raw pixel regression with a simple head.

#### MaskFeat (2021) <sub>[![Paper]](https://arxiv.org/abs/2112.09133) [![Code]](https://github.com/facebookresearch/SlowFast) [![Weights on GitHub]](https://github.com/facebookresearch/SlowFast/tree/main/projects/maskfeat#results--models)</sub>

Predicts HOG features of masked regions instead of pixels.

#### data2vec (2022) <sub>[![Paper]](https://arxiv.org/abs/2202.03555) [![Archived code]](https://github.com/facebookresearch/fairseq) [![Weights]](https://huggingface.co/facebook/data2vec-vision-base)</sub>

One self-supervised objective for vision, speech and language.

#### MSN (2022) <sub>[![Paper]](https://arxiv.org/abs/2204.07141) [![Archived code]](https://github.com/facebookresearch/msn) [![Weights]](https://huggingface.co/facebook/vit-msn-large)</sub>

Matches the representation of a masked view to that of the full image. Works well with few labels.

#### BEiT v2 (2022) <sub>[![Paper]](https://arxiv.org/abs/2208.06366) [![Code]](https://github.com/microsoft/unilm) [![Weights on GitHub]](https://github.com/microsoft/unilm/tree/master/beit2#pretrained-models)</sub>

Trains a semantic visual tokenizer as a better target for masked image modeling.

#### EVA (2022) <sub>[![Paper]](https://arxiv.org/abs/2211.07636) [![Code]](https://github.com/baaivision/EVA) [![Weights]](https://huggingface.co/BAAI/EVA)</sub>

A 1B-parameter ViT trained to reconstruct the CLIP features of masked patches.

#### I-JEPA (2023) <sub>[![Paper]](https://arxiv.org/abs/2301.08243) [![Archived code]](https://github.com/facebookresearch/ijepa) [![Weights]](https://huggingface.co/facebook/ijepa_vith14_1k)</sub>

Predicts the representations of missing image blocks rather than their pixels.

#### EVA-02 (2023) <sub>[![Paper]](https://arxiv.org/abs/2303.11331) [![Code]](https://github.com/baaivision/EVA) [![Weights]](https://huggingface.co/Yuxin-CV/EVA-02)</sub>

An updated transformer design pretrained to reconstruct CLIP features.

#### AIM (2024) <sub>[![Paper]](https://arxiv.org/abs/2401.08541) [![Code]](https://github.com/apple-aiml-research/ml-aim) [![Weights]](https://huggingface.co/apple/AIM-7B)</sub>

Autoregressive pretraining that predicts image patches in order, like a language model.

#### CAPI (2025) <sub>[![Paper]](https://arxiv.org/abs/2502.08769) [![Code]](https://github.com/facebookresearch/capi) [![Weights on GitHub]](https://github.com/facebookresearch/capi#pretrained-models)</sub>

Predicts the cluster assignments of masked patches.

#### Web-SSL (2025) <sub>[![Paper]](https://arxiv.org/abs/2504.01017) [![Code]](https://github.com/facebookresearch/webssl) [![Weights]](https://huggingface.co/facebook/webssl-dino7b-full8b-518)</sub>

Trains self-supervised models on the same web data as CLIP and matches it on visual question answering.

#### LeJEPA (2025) <sub>[![Paper]](https://arxiv.org/abs/2511.08544) [![Code]](https://github.com/galilai-group/lejepa)</sub>

Develops a theory of JEPAs and a single regularizer, SIGReg, that replaces common training heuristics.

#### Pixio (2025) <sub>[![Paper]](https://arxiv.org/abs/2512.15715) [![Code]](https://github.com/facebookresearch/pixio) [![Gated weights]](https://huggingface.co/facebook/pixio-vith16)</sub>

An updated MAE with a harder pretraining task, trained on 2B web images.

#### NEPA (2025) <sub>[![Paper]](https://arxiv.org/abs/2512.16922) [![Code]](https://github.com/SihanXU/nepa) [![Weights]](https://huggingface.co/SixAILab/nepa-large-patch14-224)</sub>

Predicts the next patch embedding with a causal transformer. No pixel reconstruction, discrete tokens or contrastive loss.

#### LingBot-Vision (2026) <sub>[![Paper]](https://arxiv.org/abs/2607.05247) [![Code]](https://github.com/robbyant/lingbot-vision) [![Weights]](https://huggingface.co/robbyant/lingbot-vision-vit-large)</sub>

Learns image boundaries and uses them as masked targets, aimed at depth estimation and other dense tasks.

## Multi-Teacher Encoders

Encoders distilled from several pretrained models, such as CLIP, DINOv2 and SAM.

#### SAM-CLIP (2023) <sub>[![Paper]](https://arxiv.org/abs/2310.15308)</sub>

Merges SAM and CLIP into a single backbone.

#### AM-RADIO (2023) <sub>[![Paper]](https://arxiv.org/abs/2312.06709) [![Code]](https://github.com/NVlabs/RADIO) [![Weights]](https://huggingface.co/nvidia/RADIO)</sub>

Distills CLIP, DINOv2 and SAM into one model.

#### Theia (2024) <sub>[![Paper]](https://arxiv.org/abs/2407.20179) [![Code]](https://github.com/rai-opensource/theia) [![Weights]](https://huggingface.co/theaiinstitute/theia-base-patch16-224-cdiv)</sub>

Distills several vision models into a compact encoder for robot learning.

#### UNIC (2024) <sub>[![Paper]](https://arxiv.org/abs/2408.05088) [![Code]](https://github.com/naver/unic) [![Weights on GitHub]](https://github.com/naver/unic#pretrained-models)</sub>

Multi-teacher distillation for classification, with teacher dropping to balance each teacher's influence.

#### RADIOv2.5 (2024) <sub>[![Paper]](https://arxiv.org/abs/2412.07679) [![Code]](https://github.com/NVlabs/RADIO) [![Weights]](https://huggingface.co/nvidia/RADIO-H)</sub>

Fixes feature shifts between resolutions and balances the teacher losses.

#### DUNE (2025) <sub>[![Paper]](https://arxiv.org/abs/2503.14405) [![Code]](https://github.com/naver/dune) [![Weights on GitHub]](https://github.com/naver/dune#pre-trained-models)</sub>

Distills one encoder from both 2D and 3D teachers.

#### SigLino (2025) <sub>[![Paper]](https://arxiv.org/abs/2512.20157) [![Code]](https://github.com/tiiuae/siglino) [![Weights]](https://huggingface.co/tiiuae/siglino-0.6B)</sub>

Distills SigLIP 2 and DINOv3 together into dense and mixture-of-experts students.

#### C-RADIOv4 (2026) <sub>[![Paper]](https://arxiv.org/abs/2601.17237) [![Code]](https://github.com/NVlabs/RADIO) [![Weights]](https://huggingface.co/nvidia/C-RADIOv4-H)</sub>

Distilled from SigLIP 2, DINOv3 and SAM 3, with better any-resolution support.

## Backbone Architectures

Architectures that vision encoders are built on.

#### ResNet (2015) <sub>[![Paper]](https://arxiv.org/abs/1512.03385) [![Code]](https://github.com/KaimingHe/deep-residual-networks) [![Weights]](https://huggingface.co/microsoft/resnet-50)</sub>

Residual connections that made very deep networks trainable.

#### DenseNet (2016) <sub>[![Paper]](https://arxiv.org/abs/1608.06993) [![Code]](https://github.com/liuzhuang13/DenseNet) [![Weights]](https://huggingface.co/timm/densenet121.tv_in1k)</sub>

Connects every layer in a block to all the layers after it.

#### BiT (2019) <sub>[![Paper]](https://arxiv.org/abs/1912.11370) [![Archived code]](https://github.com/google-research/big_transfer) [![Weights]](https://huggingface.co/google/bit-50)</sub>

Large ResNets with group normalization and weight standardization, pretrained for transfer to small datasets.

#### ViT (2020) <sub>[![Paper]](https://arxiv.org/abs/2010.11929) [![Code]](https://github.com/google-research/vision_transformer) [![Weights]](https://huggingface.co/google/vit-base-patch16-224)</sub>

Splits an image into patches and processes them with a standard transformer.

#### DeiT (2020) <sub>[![Paper]](https://arxiv.org/abs/2012.12877) [![Archived code]](https://github.com/facebookresearch/deit) [![Weights]](https://huggingface.co/facebook/deit-base-distilled-patch16-224)</sub>

Trains ViTs on ImageNet alone with the help of a distillation token.

#### PVT (2021) <sub>[![Paper]](https://arxiv.org/abs/2102.12122) [![Code]](https://github.com/whai362/PVT) [![Weights on GitHub]](https://github.com/whai362/PVT/tree/v2/classification#model-zoo)</sub>

A convolution-free pyramid transformer for detection and segmentation.

#### Swin Transformer (2021) <sub>[![Paper]](https://arxiv.org/abs/2103.14030) [![Archived code]](https://github.com/microsoft/Swin-Transformer) [![Weights]](https://huggingface.co/microsoft/swin-large-patch4-window7-224)</sub>

A hierarchical transformer with attention in shifted local windows.

#### CoAtNet (2021) <sub>[![Paper]](https://arxiv.org/abs/2106.04803)</sub>

Stacks convolution and attention stages in one network.

#### AugReg (2021) <sub>[![Paper]](https://arxiv.org/abs/2106.10270) [![Code]](https://github.com/google-research/vision_transformer) [![Weights on GitHub]](https://github.com/google-research/vision_transformer#available-vit-models)</sub>

Studies how data size, augmentation and regularization trade off when training ViTs.

#### Swin V2 (2021) <sub>[![Paper]](https://arxiv.org/abs/2111.09883) [![Archived code]](https://github.com/microsoft/Swin-Transformer) [![Weights]](https://huggingface.co/microsoft/swinv2-tiny-patch4-window16-256)</sub>

Scales Swin to 3B parameters and 1,536-pixel images.

#### ConvNeXt (2022) <sub>[![Paper]](https://arxiv.org/abs/2201.03545) [![Archived code]](https://github.com/facebookresearch/ConvNeXt) [![Weights]](https://huggingface.co/facebook/convnext-base-224)</sub>

A pure convolutional network modernized with design choices from ViTs.

#### ViTDet (2022) <sub>[![Paper]](https://arxiv.org/abs/2203.16527) [![Code]](https://github.com/facebookresearch/detectron2) [![Weights on GitHub]](https://github.com/facebookresearch/detectron2/tree/main/projects/ViTDet#pretrained-models)</sub>

Shows that a plain, non-hierarchical ViT works well for object detection.

#### MaxViT (2022) <sub>[![Paper]](https://arxiv.org/abs/2204.01697) [![Archived code]](https://github.com/google-research/maxvit) [![Weights on GitHub]](https://github.com/google-research/maxvit#pretrained-maxvit-checkpoints)</sub>

Alternates local block attention with global grid attention.

#### DeiT III (2022) <sub>[![Paper]](https://arxiv.org/abs/2204.07118) [![Archived code]](https://github.com/facebookresearch/deit) [![Weights on GitHub]](https://github.com/facebookresearch/deit/blob/main/README_revenge.md#model-zoo)</sub>

A simpler supervised training recipe that brings plain ViTs level with newer architectures.

#### InternImage (2022) <sub>[![Paper]](https://arxiv.org/abs/2211.05778) [![Code]](https://github.com/OpenGVLab/InternImage) [![Weights]](https://huggingface.co/OpenGVLab/internimage_l_22k_384)</sub>

A large convolutional model built on deformable convolutions.

#### FlexiViT (2022) <sub>[![Paper]](https://arxiv.org/abs/2212.08013) [![Code]](https://github.com/google-research/big_vision) [![Weights on GitHub]](https://github.com/google-research/big_vision/tree/main/big_vision/configs/proj/flexivit#pre-trained-paper-models)</sub>

One set of weights that works across many patch sizes.

#### ConvNeXt V2 (2023) <sub>[![Paper]](https://arxiv.org/abs/2301.00808) [![Archived code]](https://github.com/facebookresearch/ConvNeXt-V2) [![Weights]](https://huggingface.co/facebook/convnextv2-base-22k-224)</sub>

Redesigns ConvNeXt for masked autoencoder pretraining.

#### ViT-22B (2023) <sub>[![Paper]](https://arxiv.org/abs/2302.05442)</sub>

A recipe for stable training of a 22B-parameter ViT.

#### SoViT (2023) <sub>[![Paper]](https://arxiv.org/abs/2305.13035) [![Code]](https://github.com/google-research/big_vision)</sub>

Uses scaling laws to choose the model shape. SigLIP's So400m comes from here.

#### Hiera (2023) <sub>[![Paper]](https://arxiv.org/abs/2306.00989) [![Code]](https://github.com/facebookresearch/hiera) [![Weights]](https://huggingface.co/facebook/hiera-base-224-hf)</sub>

A hierarchical transformer stripped down to the basics and pretrained with MAE. Used in SAM 2.

#### NaViT (2023) <sub>[![Paper]](https://arxiv.org/abs/2307.06304)</sub>

Packs images of any resolution and aspect ratio into one training sequence.

#### Vision Mamba (2024) <sub>[![Paper]](https://arxiv.org/abs/2401.09417) [![Code]](https://github.com/hustvl/Vim) [![Weights]](https://huggingface.co/hustvl/Vim-tiny)</sub>

A vision backbone built on bidirectional state space models.

#### VMamba (2024) <sub>[![Paper]](https://arxiv.org/abs/2401.10166) [![Code]](https://github.com/MzeroMiko/VMamba) [![Weights on GitHub]](https://github.com/MzeroMiko/VMamba#classification-on-imagenet-1k)</sub>

A state space backbone that scans the image along four directions.

#### MambaVision (2024) <sub>[![Paper]](https://arxiv.org/abs/2407.08083) [![Code]](https://github.com/NVlabs/MambaVision) [![Weights]](https://huggingface.co/nvidia/MambaVision-T-1K)</sub>

A hybrid backbone with Mamba blocks first and self-attention in the final layers.

#### ViT-5 (2026) <sub>[![Paper]](https://arxiv.org/abs/2602.08071) [![Code]](https://github.com/wangf3014/ViT-5) [![Weights]](https://huggingface.co/FengWang3211/ViT-5)</sub>

Updates the plain ViT with changes to normalization, activation, position encoding and gating from the past five years.

#### CanViT (2026) <sub>[![Paper]](https://arxiv.org/abs/2603.22570) [![Code]](https://github.com/m2b3/CanViT) [![Weights]](https://huggingface.co/canvit/canvitb16-add-vpe-pretrain-g128px-s512px-in1k-dv3b16-2026-06-22)</sub>

Processes a scene as a series of glimpses and stores them in a shared scene-wide canvas.

### Efficient and On-Device

Small or fast encoders for phones, edge devices and real-time use.

#### MobileNetV2 (2018) <sub>[![Paper]](https://arxiv.org/abs/1801.04381) [![Code]](https://github.com/tensorflow/models/tree/master/research/slim/nets/mobilenet) [![Weights]](https://huggingface.co/google/mobilenet_v2_1.0_224)</sub>

Inverted residual blocks with linear bottlenecks, designed for low memory use on phones.

#### EfficientNet (2019) <sub>[![Paper]](https://arxiv.org/abs/1905.11946) [![Code]](https://github.com/tensorflow/tpu/tree/master/models/official/efficientnet) [![Weights]](https://huggingface.co/google/efficientnet-b0)</sub>

Scales network depth, width and input resolution together.

#### EfficientNetV2 (2021) <sub>[![Paper]](https://arxiv.org/abs/2104.00298) [![Archived code]](https://github.com/google/automl/tree/master/efficientnetv2) [![Weights]](https://huggingface.co/timm/tf_efficientnetv2_s.in21k_ft_in1k)</sub>

Smaller networks that train faster, found with architecture search and trained on progressively larger images.

#### MobileViT (2021) <sub>[![Paper]](https://arxiv.org/abs/2110.02178) [![Code]](https://github.com/apple-aiml-research/ml-cvnets) [![Weights]](https://huggingface.co/apple/mobilevit-small)</sub>

A lightweight hybrid of convolutions and transformers for mobile devices.

#### EfficientViT (2022) <sub>[![Paper]](https://arxiv.org/abs/2205.14756) [![Code]](https://github.com/mit-han-lab/efficientvit) [![Weights]](https://huggingface.co/han-cai/efficientvit-cls)</sub>

Multi-scale linear attention for fast high-resolution dense prediction.

#### EfficientFormer (2022) <sub>[![Paper]](https://arxiv.org/abs/2206.01191) [![Code]](https://github.com/snap-research/EfficientFormer) [![Weights]](https://huggingface.co/snap-research/efficientformer-l1-300)</sub>

A pure transformer designed around latency measured on a phone.

#### TinyViT (2022) <sub>[![Paper]](https://arxiv.org/abs/2207.10666) [![Archived code]](https://github.com/microsoft/Cream) [![Weights on GitHub]](https://github.com/microsoft/Cream/tree/main/TinyViT#model-zoo)</sub>

Small transformers distilled from large models during pretraining.

#### ToMe (2022) <sub>[![Paper]](https://arxiv.org/abs/2210.09461) [![Archived code]](https://github.com/facebookresearch/ToMe) [![Weights on GitHub]](https://github.com/facebookresearch/ToMe#training-with-mae)</sub>

Speeds up existing ViTs by merging similar tokens, without retraining.

#### FastViT (2023) <sub>[![Paper]](https://arxiv.org/abs/2303.14189) [![Code]](https://github.com/apple-aiml-research/ml-fastvit) [![Weights on GitHub]](https://github.com/apple-aiml-research/ml-fastvit#fastvit-model-zoo)</sub>

A hybrid network that merges its training-time branches for faster inference.

#### RepViT (2023) <sub>[![Paper]](https://arxiv.org/abs/2307.09283) [![Code]](https://github.com/THU-MIG/RepViT) [![Weights on GitHub]](https://github.com/THU-MIG/RepViT#repvit-revisiting--mobile-cnn-from-vit-perspective)</sub>

A mobile CNN that borrows design choices from lightweight ViTs.

#### TinyCLIP (2023) <sub>[![Paper]](https://arxiv.org/abs/2309.12314) [![Archived code]](https://github.com/microsoft/Cream) [![Weights]](https://huggingface.co/wkcn/TinyCLIP-ViT-39M-16-Text-19M-YFCC15M)</sub>

Compresses CLIP by inheriting part of its weights and imitating its image-text similarity scores.

#### MobileCLIP (2023) <sub>[![Paper]](https://arxiv.org/abs/2311.17049) [![Code]](https://github.com/apple-aiml-research/ml-mobileclip) [![Weights]](https://huggingface.co/apple/MobileCLIP-S2-OpenCLIP)</sub>

Low-latency CLIP models trained on a dataset that stores captions and embeddings from larger models.

#### MobileNetV4 (2024) <sub>[![Paper]](https://arxiv.org/abs/2404.10518) [![Code]](https://github.com/tensorflow/models/blob/master/official/vision/modeling/backbones/mobilenet.py)</sub>

Combines a universal inverted bottleneck block with architecture search. Runs fast on phone CPUs, GPUs and accelerators.

#### FastVLM (2024) <sub>[![Paper]](https://arxiv.org/abs/2412.13303) [![Code]](https://github.com/apple-aiml-research/ml-fastvlm) [![Weights]](https://huggingface.co/apple/FastVLM-0.5B)</sub>

Introduces FastViTHD, a hybrid encoder that outputs fewer tokens at high resolution.

#### MobileCLIP2 (2025) <sub>[![Paper]](https://arxiv.org/abs/2508.20691) [![Code]](https://github.com/apple-aiml-research/ml-mobileclip) [![Weights]](https://huggingface.co/apple/MobileCLIP2-S0)</sub>

Improves MobileCLIP with better teachers and captions.

#### EUPE (2026) <sub>[![Paper]](https://arxiv.org/abs/2603.22387) [![Code]](https://github.com/facebookresearch/EUPE) [![Weights]](https://huggingface.co/facebook/EUPE-ViT-B)</sub>

Distills several expert encoders into a large proxy teacher, then into one small encoder.

## Spatial and Video Encoders

### Segmentation, Geometry and Humans

Models that predict masks, depth, 3D structure or human pose.

#### CroCo v2 (2022) <sub>[![Paper]](https://arxiv.org/abs/2211.10408) [![Code]](https://github.com/naver/croco) [![Weights on GitHub]](https://github.com/naver/croco#preparation)</sub>

Learns 3D structure by completing one view of a scene from another.

#### SAM (2023) <sub>[![Paper]](https://arxiv.org/abs/2304.02643) [![Code]](https://github.com/facebookresearch/segment-anything) [![Weights]](https://huggingface.co/facebook/sam-vit-huge)</sub>

Promptable segmentation with a heavy image encoder that runs once per image.

#### DUSt3R (2023) <sub>[![Paper]](https://arxiv.org/abs/2312.14132) [![Code]](https://github.com/naver/dust3r) [![Weights]](https://huggingface.co/naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt)</sub>

Predicts a 3D point for every pixel in a pair of images, without known camera parameters.

#### Depth Anything V2 (2024) <sub>[![Paper]](https://arxiv.org/abs/2406.09414) [![Code]](https://github.com/DepthAnything/Depth-Anything-V2) [![Weights]](https://huggingface.co/depth-anything/Depth-Anything-V2-Small)</sub>

Trains a DINOv2-based depth estimator with synthetic labels and pseudo-labeled real images.

#### MASt3R (2024) <sub>[![Paper]](https://arxiv.org/abs/2406.09756) [![Code]](https://github.com/naver/mast3r) [![Weights]](https://huggingface.co/naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric)</sub>

Adds a local feature head to DUSt3R for image matching.

#### SAM 2 (2024) <sub>[![Paper]](https://arxiv.org/abs/2408.00714) [![Code]](https://github.com/facebookresearch/sam2) [![Weights]](https://huggingface.co/facebook/sam2-hiera-large)</sub>

Extends promptable segmentation to video with a Hiera encoder and streaming memory.

#### Sapiens (2024) <sub>[![Paper]](https://arxiv.org/abs/2408.12569) [![Code]](https://github.com/facebookresearch/sapiens) [![Weights]](https://huggingface.co/facebook/sapiens-pretrain-1b)</sub>

ViTs pretrained on 300M images of people at 1024-pixel resolution.

#### VGGT (2025) <sub>[![Paper]](https://arxiv.org/abs/2503.11651) [![Code]](https://github.com/facebookresearch/vggt) [![Weights]](https://huggingface.co/facebook/VGGT-1B)</sub>

Predicts camera parameters, depth, 3D points and tracks across views in one forward pass.

#### Depth Anything 3 (2025) <sub>[![Paper]](https://arxiv.org/abs/2511.10647) [![Code]](https://github.com/ByteDance-Seed/Depth-Anything-3) [![Weights]](https://huggingface.co/depth-anything/DA3-BASE)</sub>

Predicts depth and camera rays from any number of views with a plain transformer. Camera poses are optional.

#### SAM 3 (2025) <sub>[![Paper]](https://arxiv.org/abs/2511.16719) [![Code]](https://github.com/facebookresearch/sam3) [![Gated weights]](https://huggingface.co/facebook/sam3)</sub>

Detects, segments and tracks every instance of a concept given as a short phrase or an example image.

#### E-RayZer (2025) <sub>[![Paper]](https://arxiv.org/abs/2512.10950) [![Code]](https://github.com/QitaoZhao/E-RayZer) [![Weights]](https://huggingface.co/qitaoz/E-RayZer)</sub>

Learns 3D features without labels by predicting cameras and 3D Gaussians and rendering the views back.

#### Sapiens2 (2026) <sub>[![Paper]](https://arxiv.org/abs/2604.21681) [![Code]](https://github.com/facebookresearch/sapiens2) [![Weights]](https://huggingface.co/facebook/sapiens2-pretrain-1b)</sub>

Scales Sapiens to 1B images and 5B parameters and adds a contrastive objective.

### Video Encoders

Encoders that model time as well as space.

#### SlowFast (2018) <sub>[![Paper]](https://arxiv.org/abs/1812.03982) [![Code]](https://github.com/facebookresearch/SlowFast) [![Weights on GitHub]](https://github.com/facebookresearch/SlowFast/blob/main/MODEL_ZOO.md)</sub>

A slow pathway for appearance and a lightweight fast pathway for motion.

#### TimeSformer (2021) <sub>[![Paper]](https://arxiv.org/abs/2102.05095) [![Archived code]](https://github.com/facebookresearch/TimeSformer) [![Weights]](https://huggingface.co/facebook/timesformer-base-finetuned-k400)</sub>

Splits attention into separate temporal and spatial steps.

#### ViViT (2021) <sub>[![Paper]](https://arxiv.org/abs/2103.15691) [![Code]](https://github.com/google-research/scenic) [![Weights]](https://huggingface.co/google/vivit-b-16x2-kinetics400)</sub>

Compares several ways to factorize a video transformer over space and time.

#### VideoMAE (2022) <sub>[![Paper]](https://arxiv.org/abs/2203.12602) [![Code]](https://github.com/MCG-NJU/VideoMAE) [![Weights]](https://huggingface.co/MCG-NJU/videomae-base)</sub>

Masked autoencoding for video with 90 to 95% of the input masked.

#### X-CLIP (2022) <sub>[![Paper]](https://arxiv.org/abs/2208.02816) [![Archived code]](https://github.com/microsoft/VideoX/tree/master/X-CLIP) [![Weights]](https://huggingface.co/microsoft/xclip-base-patch16-zero-shot)</sub>

Extends CLIP to action recognition with cross-frame attention and video-specific prompts.

#### VideoMAE V2 (2023) <sub>[![Paper]](https://arxiv.org/abs/2303.16727) [![Code]](https://github.com/OpenGVLab/VideoMAEv2) [![Weights]](https://huggingface.co/OpenGVLab/VideoMAEv2-giant)</sub>

Scales VideoMAE to a billion parameters by masking the decoder input as well.

#### LanguageBind (2023) <sub>[![Paper]](https://arxiv.org/abs/2310.01852) [![Code]](https://github.com/PKU-YuanGroup/LanguageBind) [![Weights]](https://huggingface.co/LanguageBind/LanguageBind_Video)</sub>

Aligns video, infrared, depth and audio with a frozen language encoder.

#### VideoPrism (2024) <sub>[![Paper]](https://arxiv.org/abs/2402.13217) [![Code]](https://github.com/google-deepmind/videoprism) [![Weights]](https://huggingface.co/google/videoprism-base-f16r288)</sub>

A general video encoder pretrained on 36M captioned videos and 582M clips with noisy text.

#### InternVideo2 (2024) <sub>[![Paper]](https://arxiv.org/abs/2403.15377) [![Code]](https://github.com/OpenGVLab/InternVideo) [![Gated weights]](https://huggingface.co/OpenGVLab/InternVideo2-Stage2_1B-224p-f4)</sub>

Trains in three stages: masked video modeling, multimodal contrastive learning and next-token prediction.

#### V-JEPA (2024) <sub>[![Paper]](https://arxiv.org/abs/2404.08471) [![Code]](https://github.com/facebookresearch/jepa) [![Weights on GitHub]](https://github.com/facebookresearch/jepa#pretrained-models)</sub>

Learns video features by predicting masked regions in feature space.

#### V-JEPA 2 (2025) <sub>[![Paper]](https://arxiv.org/abs/2506.09985) [![Code]](https://github.com/facebookresearch/vjepa2) [![Weights]](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256)</sub>

Trains V-JEPA on over 1M hours of video and applies it to robot planning.

#### PE-AV (2025) <sub>[![Paper]](https://arxiv.org/abs/2512.19687) [![Code]](https://github.com/facebookresearch/perception_models) [![Weights]](https://huggingface.co/facebook/pe-av-large)</sub>

Extends Perception Encoder to audio, with joint embeddings for audio, video and text.

#### OneVision-Encoder (2026) <sub>[![Paper]](https://arxiv.org/abs/2602.08683) [![Code]](https://github.com/EvolvingLMMs-Lab/OneVision-Encoder) [![Weights]](https://huggingface.co/lmms-lab-encoder/onevision-encoder-large)</sub>

Selects patches the way a video codec does and encodes only the 3.1 to 25% that carry the most information.

#### OmniStream (2026) <sub>[![Paper]](https://arxiv.org/abs/2603.12265) [![Code]](https://github.com/Go2Heart/OmniStream) [![Weights]](https://huggingface.co/StreamFormer/OmniStream)</sub>

A causal backbone that processes video frame by frame for perception, reconstruction and action.

#### V-JEPA 2.1 (2026) <sub>[![Paper]](https://arxiv.org/abs/2603.14482) [![Code]](https://github.com/facebookresearch/vjepa2) [![Weights on GitHub]](https://github.com/facebookresearch/vjepa2#v-jepa-21-pretrained-checkpoints)</sub>

Applies the predictive loss to visible tokens as well as masked ones, for better dense features.

#### Mage-ViT (2026) <sub>[![Paper]](https://arxiv.org/abs/2607.24904) [![Code]](https://github.com/microsoft/Mage/tree/main/mage_vl) [![Weights]](https://huggingface.co/microsoft/Mage-ViT)</sub>

Encodes full anchor frames plus only the patches that change between them, based on codec motion vectors and residuals. Trained from scratch without labels.

#### MoE-ViE (2026) <sub>[![Paper]](https://arxiv.org/abs/2608.17402) [![Code]](https://github.com/facebookresearch/moe_vie) [![Weights]](https://huggingface.co/facebook/MoEViE-H14-448)</sub>

CLIP-style image and video encoders with fine-grained mixture-of-experts layers.

#### LeVJEPA (2026) <sub>[![Paper]](https://arxiv.org/abs/2608.27395) [![Code]](https://github.com/MLO-lab/LeVJEPA) [![Weights]](https://huggingface.co/galilai-group/LeVJEPA-VideoMix-Large)</sub>

Brings the LeJEPA objective to video. Random token dropping cuts the pretraining cost.

#### CoVisco (2026) <sub>[![Paper]](https://arxiv.org/abs/2609.39924) [![Code]](https://github.com/ernie-research/CoVisco) [![Weights]](https://huggingface.co/ernie-research/CoVisco-L-14)</sub>

Takes codec data as input and condenses each video segment into a few learned tokens.

#### Ocula (2026) <sub>[![Paper]](https://arxiv.org/abs/2612.02359) [![Code]](https://github.com/hku-sail/Ocula) [![Adapter]](https://huggingface.co/Ocula-ASP/Ocula-Qwen3-VL-4B) [![Base model]](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17)</sub>

Chooses where to look next based on what it has already seen. Samples finely near the gaze and coarsely elsewhere.

#### CausalViT (2026) <sub>[![Paper]](https://arxiv.org/abs/2612.11463)</sub>

A causal video encoder that keeps a fixed-size memory of past frames and scales to millions of tokens.

### Feature Upsampling

Methods that turn low-resolution encoder features into pixel-level ones.

#### FeatUp (2024) <sub>[![Paper]](https://arxiv.org/abs/2403.10516) [![Code]](https://github.com/mhamilton723/FeatUp) [![Weights on GitHub]](https://github.com/mhamilton723/FeatUp#using-pretrained-upsamplers)</sub>

Uses multiple views of the same image to reconstruct a higher-resolution feature map.

#### FeatSharp (2025) <sub>[![Paper]](https://arxiv.org/abs/2502.16025) [![Code]](https://github.com/NVlabs/FeatSharp)</sub>

Combines several views of an image to sharpen features at low cost.

#### LoftUp (2025) <sub>[![Paper]](https://arxiv.org/abs/2504.14032) [![Code]](https://github.com/andrehuang/loftup) [![Weights]](https://huggingface.co/haiwen/loftup-dinov2b)</sub>

A coordinate-based upsampler that uses the original image as a guide.

#### JAFAR (2025) <sub>[![Paper]](https://arxiv.org/abs/2506.11136) [![Code]](https://github.com/PaulCouairon/JAFAR) [![Weights on GitHub]](https://github.com/PaulCouairon/JAFAR#-available-models)</sub>

A lightweight attention-based upsampler for any output resolution.

#### AnyUp (2025) <sub>[![Paper]](https://arxiv.org/abs/2510.12764) [![Code]](https://github.com/wimmerth/anyup) [![Weights on GitHub]](https://github.com/wimmerth/anyup/releases/tag/checkpoint)</sub>

Upsamples features from any backbone to any resolution without retraining.

#### NAF (2025) <sub>[![Paper]](https://arxiv.org/abs/2511.18452) [![Code]](https://github.com/valeoai/NAF) [![Weights on GitHub]](https://github.com/valeoai/NAF/releases/tag/model)</sub>

Upsamples features from any backbone with local attention guided by the input image.

## Retrieval and Matching

### Instance and Place Retrieval

Global descriptors for finding the same object or place across changes in viewpoint and lighting.

#### NetVLAD (2015) <sub>[![Paper]](https://arxiv.org/abs/1511.07247) [![Code]](https://github.com/Relja/netvlad) [![Weights on GitHub]](https://github.com/Relja/netvlad#our-trained-networks)</sub>

A trainable VLAD pooling layer for place recognition.

#### GeM (2017) <sub>[![Paper]](https://arxiv.org/abs/1711.02512) [![Code]](https://github.com/filipradenovic/cnnimageretrieval-pytorch) [![Weights on GitHub]](https://github.com/filipradenovic/cnnimageretrieval-pytorch#networks-with-projection-fc-layer-after-global-pooling)</sub>

A trainable pooling layer that generalizes max and average pooling, used for image retrieval.

#### DELG (2020) <sub>[![Paper]](https://arxiv.org/abs/2001.05027) [![Code]](https://github.com/tensorflow/models/tree/master/research/delf) [![Weights on GitHub]](https://github.com/tensorflow/models/tree/master/research/delf#pre-trained-models)</sub>

Global and local features from a single model, for image retrieval and re-ranking.

#### AnyLoc (2023) <sub>[![Paper]](https://arxiv.org/abs/2308.00688) [![Code]](https://github.com/AnyLoc/AnyLoc)</sub>

Place recognition with frozen self-supervised features, without retraining or fine-tuning.

#### SALAD (2023) <sub>[![Paper]](https://arxiv.org/abs/2311.15937) [![Code]](https://github.com/serizba/salad) [![Weights on GitHub]](https://github.com/serizba/salad#evaluation)</sub>

Pools fine-tuned DINOv2 features with optimal transport and discards uninformative patches.

#### MegaLoc (2025) <sub>[![Paper]](https://arxiv.org/abs/2502.17237) [![Code]](https://github.com/gmberton/MegaLoc) [![Weights]](https://huggingface.co/gberton/MegaLoc)</sub>

One global descriptor trained on several datasets for place recognition, landmark retrieval and visual localization.

### Local Features

Keypoints and descriptors for matching the same points across photos. [LightGlue](https://github.com/cvg/LightGlue) can match features from SuperPoint, DISK and ALIKED.

#### SuperPoint (2017) <sub>[![Paper]](https://arxiv.org/abs/1712.07629) [![Code]](https://github.com/magicleap/SuperPointPretrainedNetwork) [![Weights on GitHub]](https://github.com/magicleap/SuperPointPretrainedNetwork/blob/master/superpoint_v1.pth)</sub>

A self-supervised network that detects keypoints and computes their descriptors in one forward pass.

#### D2-Net (2019) <sub>[![Paper]](https://arxiv.org/abs/1905.03561) [![Code]](https://github.com/mihaidusmanu/d2-net) [![Weights on GitHub]](https://github.com/mihaidusmanu/d2-net#downloading-the-models)</sub>

One CNN that works as both keypoint detector and dense descriptor.

#### DISK (2020) <sub>[![Paper]](https://arxiv.org/abs/2006.13566) [![Code]](https://github.com/cvlab-epfl/disk) [![Weights on GitHub]](https://github.com/cvlab-epfl/disk/blob/master/depth-save.pth)</sub>

Learns detection and description end to end with reinforcement learning.

#### ALIKED (2023) <sub>[![Paper]](https://arxiv.org/abs/2304.03608) [![Code]](https://github.com/Shiaoming/ALIKED) [![Weights on GitHub]](https://github.com/Shiaoming/ALIKED/tree/main/models)</sub>

Computes descriptors only at keypoints, using sampling positions learned for each one.

#### XFeat (2024) <sub>[![Paper]](https://arxiv.org/abs/2404.19174) [![Code]](https://github.com/verlab/accelerated_features) [![Weights on GitHub]](https://github.com/verlab/accelerated_features/blob/main/weights/xfeat.pt)</sub>

A lightweight CNN for sparse or semi-dense matching on devices with limited compute.

### Multimodal Retrieval

Embedding models that put images, text and other inputs in one space for search.

#### Nomic Embed Vision (2024) <sub>[![Paper]](https://arxiv.org/abs/2406.18587) [![Code]](https://github.com/nomic-ai/contrastors) [![Weights]](https://huggingface.co/nomic-ai/nomic-embed-vision-v1.5)</sub>

An image encoder aligned to the embedding space of Nomic Embed Text v1.5.

#### jina-clip-v2 (2024) <sub>[![Paper]](https://arxiv.org/abs/2412.08802) [![Code on Hugging Face]](https://huggingface.co/jinaai/jina-clip-implementation) [![Weights]](https://huggingface.co/jinaai/jina-clip-v2)</sub>

Multilingual image-text embeddings. Vectors can be shortened to save storage.

#### VLM2Vec-V2 (2025) <sub>[![Paper]](https://arxiv.org/abs/2507.04590) [![Code]](https://github.com/TIGER-AI-Lab/VLM2Vec) [![Adapter]](https://huggingface.co/VLM2Vec/VLM2Vec-V2.0) [![Base model]](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct)</sub>

A general embedding model for images, videos and document pages, released with the MMEB-V2 benchmark.

#### Qwen3-VL-Embedding (2026) <sub>[![Paper]](https://arxiv.org/abs/2601.04720) [![Code]](https://github.com/QwenLM/Qwen3-VL-Embedding) [![Weights]](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B)</sub>

Embeds text, images, document pages and video in one space, with inputs up to 32k tokens.

#### EmbeddingGemma 2 (2026) <sub>[![Paper]](https://arxiv.org/abs/2610.37364) [![Code]](https://github.com/huggingface/transformers/blob/main/src/transformers/models/embedding_gemma2/modeling_embedding_gemma2.py) [![Weights]](https://huggingface.co/google/embeddinggemma-2)</sub>

An open embedding model for text, images, audio and video. Loads only the modality encoders you need.

#### WeMM-Embedding-Omni (2026) <sub>[![Paper]](https://arxiv.org/abs/2612.15097) [![Code]](https://github.com/Tencent/WeMM-Embedding) [![Weights]](https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B)</sub>

Embeds interleaved text, images, audio and video with sound. Output vectors can be shortened to save index space.

## Encoders Built for Vision-Language Models

Vision towers designed or adapted for a specific multimodal model.

#### InternViT (2023) <sub>[![Paper]](https://arxiv.org/abs/2312.14238) [![Code]](https://github.com/OpenGVLab/InternVL) [![Weights]](https://huggingface.co/OpenGVLab/InternViT-6B-224px)</sub>

The 6B-parameter ViT from the original InternVL, for 224 × 224 images.

#### OryxViT (2024) <sub>[![Paper]](https://arxiv.org/abs/2409.12961) [![Code]](https://github.com/Oryx-mllm/Oryx) [![Weights]](https://huggingface.co/THUdyh/Oryx-ViT)</sub>

Encodes images and video at their native resolution.

#### InternViT 2.5 (2024) <sub>[![Paper]](https://arxiv.org/abs/2412.05271) [![Code]](https://github.com/OpenGVLab/InternVL) [![Weights]](https://huggingface.co/OpenGVLab/InternViT-6B-448px-V2_5)</sub>

The 448-pixel InternViT, trained further with next-token prediction before multimodal fine-tuning.

#### Qwen2.5-VL ViT (2025) <sub>[![Paper]](https://arxiv.org/abs/2502.13923) [![Code]](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py) [![Weights]](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)</sub>

A native-resolution ViT trained from scratch, with window attention to reduce compute.

#### MoonViT (2025) <sub>[![Paper]](https://arxiv.org/abs/2504.07491) [![Code on Hugging Face]](https://huggingface.co/moonshotai/MoonViT-SO-400M/blob/main/modeling_moonvit.py) [![Weights]](https://huggingface.co/moonshotai/MoonViT-SO-400M)</sub>

A native-resolution encoder used in Kimi-VL, initialized from SigLIP.

#### DeepEncoder (2025) <sub>[![Paper]](https://arxiv.org/abs/2510.18234) [![Code]](https://github.com/deepseek-ai/DeepSeek-OCR) [![Weights]](https://huggingface.co/deepseek-ai/DeepSeek-OCR)</sub>

SAM and CLIP in series with a token compressor between them, from DeepSeek-OCR.

#### DeepEncoder V2 (2026) <sub>[![Paper]](https://arxiv.org/abs/2601.20552) [![Code]](https://github.com/deepseek-ai/DeepSeek-OCR-2) [![Weights]](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2)</sub>

Swaps DeepEncoder's CLIP stage for a small language model that reorders visual tokens by content. From DeepSeek-OCR 2.

#### Penguin-Encoder (2026) <sub>[![Paper]](https://arxiv.org/abs/2603.06569) [![Code]](https://github.com/tencent-ailab/Penguin-VL) [![Weights]](https://huggingface.co/tencent/Penguin-Encoder)</sub>

A vision encoder initialized from a text-only language model instead of CLIP.

#### LLaVA-UHD v4 (2026) <sub>[![Paper]](https://arxiv.org/abs/2605.08985) [![Code]](https://github.com/THUMAI-Lab/LLaVA-UHD-v4) [![Weights]](https://huggingface.co/PhoenixGS/LLaVA-UHD-v4-8M)</sub>

Finds that encoding image slices beats global encoding, and compresses tokens inside the ViT.

#### Stateful Visual Encoder (2026) <sub>[![Paper]](https://arxiv.org/abs/2606.04433) [![Code]](https://github.com/StatefulVisualEncoders/StatefulVisualEncoders)</sub>

Conditions each image's features on earlier images to catch small changes between them.

## Domain-Specific Encoders

### Robotics

#### MVP (2022) <sub>[![Paper]](https://arxiv.org/abs/2203.06173) [![Code]](https://github.com/ir413/mvp)</sub>

Masked pretraining on natural images, with the frozen encoder used for motor control.

#### R3M (2022) <sub>[![Paper]](https://arxiv.org/abs/2203.12601) [![Archived code]](https://github.com/facebookresearch/r3m) [![Weights]](https://huggingface.co/surajnair/r3m-50)</sub>

Pretrained on Ego4D human video for robot manipulation.

#### VIP (2022) <sub>[![Paper]](https://arxiv.org/abs/2210.00030) [![Archived code]](https://github.com/facebookresearch/vip) [![Weights on GitHub]](https://github.com/facebookresearch/vip#vip-usage-examples)</sub>

Learns a representation from human video that doubles as a reward function.

#### Voltron (2023) <sub>[![Paper]](https://arxiv.org/abs/2302.12766) [![Code]](https://github.com/siddk/voltron-robotics) [![Weights on GitHub]](https://github.com/siddk/voltron-robotics#voltronavailable_models)</sub>

Learns robot representations from human videos and their captions.

#### VC-1 (2023) <sub>[![Paper]](https://arxiv.org/abs/2303.18240) [![Code]](https://github.com/facebookresearch/eai-vc) [![Weights]](https://huggingface.co/facebook/vc1-large)</sub>

Compares pretrained encoders on 17 robot tasks and finds no single winner. The released model is trained on egocentric video and ImageNet.

#### SPA (2024) <sub>[![Paper]](https://arxiv.org/abs/2410.08208) [![Code]](https://github.com/HaoyiZhu/SPA) [![Weights]](https://huggingface.co/HaoyiZhu/SPA)</sub>

Gives a plain ViT 3D awareness through neural rendering.

#### DeFM (2026) <sub>[![Paper]](https://arxiv.org/abs/2601.18923) [![Code]](https://github.com/leggedrobotics/defm) [![Weights]](https://huggingface.co/leggedrobotics/defm)</sub>

DINO-style self-distillation on 60M depth images, for robots with depth sensors.

### Medicine

#### BiomedCLIP (2023) <sub>[![Paper]](https://arxiv.org/abs/2303.00915) [![Code]](https://github.com/microsoft/BiomedCLIP_data_pipeline) [![Weights]](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224)</sub>

CLIP trained on 15M figure-caption pairs from biomedical articles.

#### MedSAM (2023) <sub>[![Paper]](https://arxiv.org/abs/2304.12306) [![Code]](https://github.com/bowang-lab/MedSAM) [![Weights]](https://huggingface.co/wanglab/medsam-vit-base)</sub>

SAM fine-tuned on 1.57M image-mask pairs from 10 medical imaging modalities.

#### CONCH (2023) <sub>[![Paper]](https://arxiv.org/abs/2307.12914) [![Code]](https://github.com/mahmoodlab/CONCH) [![Gated weights]](https://huggingface.co/MahmoodLab/CONCH)</sub>

An image-text model for pathology, trained on over 1.17M image-caption pairs.

#### PLIP (2023) <sub>[![Paper on PubMed]](https://pubmed.ncbi.nlm.nih.gov/37592105/) [![Code]](https://github.com/PathologyFoundation/plip) [![Weights]](https://huggingface.co/vinid/plip)</sub>

CLIP fine-tuned on 208,414 pathology images with descriptions that clinicians shared on Twitter and other public forums.

#### UNI (2023) <sub>[![Paper]](https://arxiv.org/abs/2308.15474) [![Code]](https://github.com/mahmoodlab/UNI) [![Gated weights]](https://huggingface.co/MahmoodLab/UNI)</sub>

A self-supervised pathology encoder trained on over 100M tissue patches from more than 100,000 slides.

#### RETFound (2023) <sub>[![Paper on PubMed]](https://pubmed.ncbi.nlm.nih.gov/37704728/) [![Code]](https://github.com/rmaphoh/RETFound) [![Gated weights]](https://huggingface.co/YukunZhou/RETFound_mae_natureCFP)</sub>

Self-supervised pretraining on 1.6M retinal images. Adapts to eye disease detection and to predicting systemic conditions such as heart failure.

#### RAD-DINO (2024) <sub>[![Paper]](https://arxiv.org/abs/2401.10815) [![Weights]](https://huggingface.co/microsoft/rad-dino)</sub>

A chest X-ray encoder trained on images alone, without radiology reports.

#### CT-CLIP (2024) <sub>[![Paper]](https://arxiv.org/abs/2403.17834) [![Code]](https://github.com/ibrahimethemhamamci/CT-CLIP) [![Gated weights]](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE/tree/main/models/CT-CLIP-Related)</sub>

Aligns 3D chest CT scans with their radiology reports.

#### Prov-GigaPath (2024) <sub>[![Paper on PubMed]](https://pubmed.ncbi.nlm.nih.gov/38778098/) [![Code]](https://github.com/prov-gigapath/prov-gigapath) [![Gated weights]](https://huggingface.co/prov-gigapath/prov-gigapath)</sub>

A pathology model with both tile-level and slide-level encoders.

#### Merlin (2024) <sub>[![Paper]](https://arxiv.org/abs/2406.06512) [![Code]](https://github.com/StanfordMIMI/Merlin) [![Weights]](https://huggingface.co/stanfordmimi/Merlin)</sub>

A 3D model for abdominal CT, trained with radiology reports and diagnosis codes.

#### Virchow2 (2024) <sub>[![Paper]](https://arxiv.org/abs/2408.00738) [![Gated weights]](https://huggingface.co/paige-ai/Virchow2)</sub>

Pathology encoders trained on 3.1M whole-slide images.

#### MedSigLIP (2025) <sub>[![Paper]](https://arxiv.org/abs/2507.05201) [![Code]](https://github.com/Google-Health/medgemma) [![Gated weights]](https://huggingface.co/google/medsiglip-448)</sub>

A medical image-text encoder, released with MedGemma.

### Earth Observation

Encoders for satellite, radar and other Earth observation data. Google also publishes [precomputed AlphaEarth embeddings](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL) for each year at 10 m resolution.

#### SatMAE (2022) <sub>[![Paper]](https://arxiv.org/abs/2207.08051) [![Code]](https://github.com/sustainlab-group/SatMAE) [![Weights on GitHub]](https://github.com/sustainlab-group/SatMAE#model-weights)</sub>

Masked autoencoding for temporal and multispectral satellite images.

#### Scale-MAE (2022) <sub>[![Paper]](https://arxiv.org/abs/2212.14532) [![Code]](https://github.com/bair-climate-initiative/scale-mae) [![Weights on GitHub]](https://github.com/bair-climate-initiative/scale-mae#pretrained-models)</sub>

Scales the positional encoding by the ground area an image covers, not by its resolution.

#### RemoteCLIP (2023) <sub>[![Paper]](https://arxiv.org/abs/2306.11029) [![Code]](https://github.com/ChenDelong1999/RemoteCLIP) [![Weights]](https://huggingface.co/chendelong/RemoteCLIP)</sub>

CLIP for satellite and drone images, trained on box and mask annotations converted into captions.

#### CROMA (2023) <sub>[![Paper]](https://arxiv.org/abs/2311.00566) [![Code]](https://github.com/antofuller/CROMA) [![Weights]](https://huggingface.co/antofuller/CROMA)</sub>

Combines contrastive and masked learning on aligned radar and optical images.

#### DOFA (2024) <sub>[![Paper]](https://arxiv.org/abs/2403.15356) [![Code]](https://github.com/zhu-xlab/DOFA) [![Weights]](https://huggingface.co/earthflow/DOFA)</sub>

One model for many sensors, conditioned on the wavelength of each band.

#### Prithvi-EO-2.0 (2024) <sub>[![Paper]](https://arxiv.org/abs/2412.02732) [![Code]](https://github.com/team-odsi/Prithvi-EO-2.0) [![Weights]](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-600M)</sub>

Trained on 4.2M global time series from NASA's Landsat and Sentinel-2 archive.

#### AnySat (2024) <sub>[![Paper]](https://arxiv.org/abs/2412.14123) [![Code]](https://github.com/gastruc/AnySat) [![Weights]](https://huggingface.co/g-astruc/AnySat)</sub>

One model for many resolutions, scales and sensors.

#### Galileo (2025) <sub>[![Paper]](https://arxiv.org/abs/2502.09356) [![Code]](https://github.com/nasaharvest/galileo) [![Weights]](https://huggingface.co/nasaharvest/galileo)</sub>

One model for optical, radar, elevation and weather data, with global and local features.

#### TerraMind (2025) <sub>[![Paper]](https://arxiv.org/abs/2504.11171) [![Code]](https://github.com/IBM/terramind) [![Weights]](https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-large)</sub>

A generative model for Earth observation. It can generate missing modalities and use them as extra input.

#### AlphaEarth Foundations (2025) <sub>[![Paper]](https://arxiv.org/abs/2507.22291)</sub>

Combines many data sources into global, annual embeddings for mapping with few labels.

#### OlmoEarth (2025) <sub>[![Paper]](https://arxiv.org/abs/2511.13655) [![Code]](https://github.com/allenai/olmoearth_pretrain) [![Weights]](https://huggingface.co/allenai/OlmoEarth-v1-Base)</sub>

An open multimodal model for Earth observation data over space and time, trained with masked modeling in latent space.

### Biology

#### MegaDescriptor (2023) <sub>[![Paper]](https://arxiv.org/abs/2311.09118) [![Code]](https://github.com/WildlifeDatasets/wildlife-datasets) [![Weights]](https://huggingface.co/BVRA/MegaDescriptor-L-384)</sub>

Re-identifies individual animals across many species. Released with the WildlifeDatasets toolkit.

#### BioCLIP (2023) <sub>[![Paper]](https://arxiv.org/abs/2311.18803) [![Code]](https://github.com/Imageomics/bioclip) [![Weights]](https://huggingface.co/imageomics/bioclip)</sub>

A CLIP model for the tree of life, trained with taxonomic labels.

#### CA-MAE (2024) <sub>[![Paper]](https://arxiv.org/abs/2404.10242) [![Code]](https://github.com/recursionpharma/maes_microscopy) [![Weights]](https://huggingface.co/recursionpharma/OpenPhenom)</sub>

Masked autoencoding for cell microscopy that accepts any number and order of channels. The linked weights are OpenPhenom, the public ViT-S/16.

#### BioCLIP 2 (2025) <sub>[![Paper]](https://arxiv.org/abs/2505.23883) [![Code]](https://github.com/Imageomics/bioclip-2) [![Weights]](https://huggingface.co/imageomics/bioclip-2)</sub>

Scales BioCLIP to 214M images. Its features also capture traits it was not trained on, such as habitat and beak size.

### Documents

#### Donut (2021) <sub>[![Paper]](https://arxiv.org/abs/2111.15664) [![Code]](https://github.com/clovaai/donut) [![Weights]](https://huggingface.co/naver-clova-ix/donut-base)</sub>

Reads document images directly with a Swin encoder and a text decoder, without OCR.

#### DiT (2022) <sub>[![Paper]](https://arxiv.org/abs/2203.02378) [![Code]](https://github.com/microsoft/unilm/tree/master/dit) [![Weights]](https://huggingface.co/microsoft/dit-base)</sub>

Document Image Transformer. Applies BEiT-style masked prediction to 42M unlabeled page images.

#### LayoutLMv3 (2022) <sub>[![Paper]](https://arxiv.org/abs/2204.08387) [![Code]](https://github.com/microsoft/unilm/tree/master/layoutlmv3) [![Weights]](https://huggingface.co/microsoft/layoutlmv3-base)</sub>

Masks both words and image patches and learns to align them.

#### ColPali (2024) <sub>[![Paper]](https://arxiv.org/abs/2407.01449) [![Code]](https://github.com/illuin-tech/colpali) [![Adapter]](https://huggingface.co/vidore/colpali-v1.3) [![Base model]](https://huggingface.co/vidore/colpaligemma-3b-pt-448-base)</sub>

Retrieves document pages as images by matching query tokens to patch embeddings.

#### MonkeyOCRv2 (2026) <sub>[![Paper]](https://arxiv.org/abs/2607.11562) [![Code]](https://github.com/Yuliang-Liu/MonkeyOCRv2) [![Weights]](https://huggingface.co/zenosai/MonkeyOCRv2-B)</sub>

Compact encoders pretrained from scratch on 113M document samples.

## Benchmarks and Analysis

Papers that evaluate, compare or analyze vision encoders.

#### Revisited Oxford and Paris (2018) <sub>[![Paper]](https://arxiv.org/abs/1803.11285) [![Code]](https://github.com/filipradenovic/revisitop)</sub>

Landmark retrieval benchmark with corrected labels, three difficulty levels and 1M distractor images.

#### VTAB (2019) <sub>[![Paper]](https://arxiv.org/abs/1910.04867) [![Code]](https://github.com/google-research/task_adaptation)</sub>

Measures how well representations transfer to 19 varied tasks with few examples.

#### Winoground (2022) <sub>[![Paper]](https://arxiv.org/abs/2204.03162)</sub>

Tests whether a model can match two images to two captions that use the same words in a different order.

#### ARO (2022) <sub>[![Paper]](https://arxiv.org/abs/2210.01936) [![Code]](https://github.com/mertyg/vision-language-models-are-bows) [![Weights on GitHub]](https://github.com/mertyg/vision-language-models-are-bows#models)</sub>

Tests attributes, relations and word order, and finds that image-text models often treat captions as bags of words.

#### DataComp (2023) <sub>[![Paper]](https://arxiv.org/abs/2304.14108) [![Code]](https://github.com/mlfoundations/datacomp) [![Weights]](https://huggingface.co/laion/CLIP-ViT-L-14-DataComp.XL-s13B-b90K)</sub>

A benchmark for CLIP training data. The training code is fixed and the resulting models are tested on 38 downstream test sets.

#### Battle of the Backbones (2023) <sub>[![Paper]](https://arxiv.org/abs/2310.19909) [![Code]](https://github.com/hsouri/Battle-of-the-Backbones)</sub>

A large comparison of pretrained backbones on classification, detection and other tasks.

#### Eyes Wide Shut (2024) <sub>[![Paper]](https://arxiv.org/abs/2401.06209) [![Code]](https://github.com/tsb0601/MMVP) [![Weights]](https://huggingface.co/MMVP/MoF_Models)</sub>

Finds image pairs that CLIP confuses despite clear visual differences and turns them into the MMVP benchmark.

#### Prismatic VLMs (2024) <sub>[![Paper]](https://arxiv.org/abs/2402.07865) [![Code]](https://github.com/TRI-ML/prismatic-vlms) [![Weights]](https://huggingface.co/TRI-ML/prismatic-vlms)</sub>

Compares vision encoders and other design choices for vision-language models.

#### Probe3D (2024) <sub>[![Paper]](https://arxiv.org/abs/2404.08636) [![Code]](https://github.com/mbanani/probe3d)</sub>

Probes how well visual foundation models capture 3D structure.

#### The Platonic Representation Hypothesis (2024) <sub>[![Paper]](https://arxiv.org/abs/2405.07987) [![Code]](https://github.com/minyoungg/platonic-rep)</sub>

Argues that vision and language models converge to similar representations as they grow.

#### Cambrian-1 (2024) <sub>[![Paper]](https://arxiv.org/abs/2406.16860) [![Code]](https://github.com/cambrian-mllm/cambrian) [![Weights]](https://huggingface.co/nyu-visionx/cambrian-8b)</sub>

Compares more than 20 vision encoders inside multimodal language models.

#### Eagle (2024) <sub>[![Paper]](https://arxiv.org/abs/2408.15998) [![Code]](https://github.com/NVlabs/Eagle) [![Weights]](https://huggingface.co/NVEagle/Eagle-X5-7B)</sub>

Finds that simply concatenating tokens from several vision encoders works as well as more complex mixing.

#### MIEB (2025) <sub>[![Paper]](https://arxiv.org/abs/2504.10471) [![Code]](https://github.com/embeddings-benchmark/mteb)</sub>

Benchmarks 50 image and image-text embedding models on 130 tasks in 38 languages.

#### RAE (2025) <sub>[![Paper]](https://arxiv.org/abs/2510.11690) [![Code]](https://github.com/bytetriper/RAE) [![Weights]](https://huggingface.co/nyu-visionx/RAE-collections)</sub>

Replaces the VAE in diffusion transformers with frozen encoders such as DINO and SigLIP.

#### MMEB-V3 (2026) <sub>[![Paper]](https://arxiv.org/abs/2604.23321) [![Code]](https://github.com/TIGER-AI-Lab/VLM2Vec)</sub>

Benchmarks embeddings across text, images, video, audio and agent tasks.

#### Scaling Laws for Encoder-Free Pretraining (2026) <sub>[![Paper]](https://arxiv.org/abs/2609.35457)</sub>

Compares scaling laws for multimodal models with and without a pretrained vision encoder.

#### RAVEL (2026) <sub>[![Paper]](https://arxiv.org/abs/2610.05413) [![Code]](https://github.com/JuntaoTang/MLLM-VisionEncoder-Eval) [![Weights]](https://huggingface.co/336labs/VisionEncoder-to-MLLM-ModelZoo)</sub>

Predicts how well an encoder will work in a multimodal model without training one.

#### Unbundling Multimodal Vision Encoding (2026) <sub>[![Paper]](https://arxiv.org/abs/2611.17334)</sub>

Separates the effects of pretraining, extra capacity and placement of the vision encoder.

## Libraries

- [timm](https://github.com/huggingface/pytorch-image-models) - PyTorch backbones with pretrained weights and a common feature extraction API.
- [Transformers](https://github.com/huggingface/transformers) - Loads many of the encoders above through one API.
- [OpenCLIP](https://github.com/mlfoundations/open_clip) - Training and inference for CLIP-style models.
- [Big Vision](https://github.com/google-research/big_vision) - Google's JAX codebase behind SigLIP, LiT and CapPa.
- [LightlySSL](https://github.com/lightly-ai/lightly) - Building blocks for self-supervised learning on images.
- [LightlyTrain](https://github.com/lightly-ai/lightly-train) - Pretraining, distillation and fine-tuning on your own images.
- [solo-learn](https://github.com/vturrisi/solo-learn) - Self-supervised methods implemented in PyTorch Lightning.
- [CLIP Benchmark](https://github.com/LAION-AI/CLIP_benchmark) - Evaluates CLIP-like models on standard zero-shot and retrieval tasks.
- [Sentence Transformers](https://github.com/huggingface/sentence-transformers) - Computes and fine-tunes text and multimodal embeddings for search.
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

Additions and corrections are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for the format. Each linked project has its own license.

[Back to contents](#contents)

[Paper]: https://img.shields.io/badge/Paper-b31b1b?style=flat-square&logo=arxiv&logoColor=fff
[Paper on PubMed]: https://img.shields.io/badge/Paper-b31b1b?style=flat-square&logo=pubmed&logoColor=fff
[Code]: https://img.shields.io/badge/Code-24292f?style=flat-square&logo=github&logoColor=fff
[Archived code]: https://img.shields.io/badge/Code-archived-6e7781?style=flat-square&logo=github&logoColor=fff&labelColor=24292f
[Code on Hugging Face]: https://img.shields.io/badge/Code-24292f?style=flat-square&logo=huggingface&logoColor=ffd21e
[Weights]: https://img.shields.io/badge/Weights-ffd21e?style=flat-square&logo=huggingface&logoColor=000
[Gated weights]: https://img.shields.io/badge/Weights-gated-6e7781?style=flat-square&logo=huggingface&logoColor=000&labelColor=ffd21e
[Weights on GitHub]: https://img.shields.io/badge/Weights-ffd21e?style=flat-square&logo=github&logoColor=000
[Adapter]: https://img.shields.io/badge/Adapter-ffd21e?style=flat-square&logo=huggingface&logoColor=000
[Base model]: https://img.shields.io/badge/Base_model-ffd21e?style=flat-square&logo=huggingface&logoColor=000
