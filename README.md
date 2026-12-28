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

#### ALIGN (2021)

A dual encoder trained on over 1B noisy alt-text pairs. Shows that scale can make up for the noise.

[![Paper]](https://arxiv.org/abs/2102.05918)

#### CLIP (2021)

Trains image and text encoders together on 400M web pairs. Can classify images zero-shot from text prompts.

[![Paper]](https://arxiv.org/abs/2103.00020) [![Code]](https://github.com/openai/CLIP) [![Weights]](https://huggingface.co/openai/clip-vit-large-patch14)

#### DeCLIP (2021)

Adds self-supervision and nearest-neighbor supervision to train CLIP on less data.

[![Paper]](https://arxiv.org/abs/2110.05208) [![Code]](https://github.com/Sense-GVT/DeCLIP)

#### FILIP (2021)

Matches image patches to text tokens instead of comparing two global vectors.

[![Paper]](https://arxiv.org/abs/2111.07783)

#### LiT (2021)

Keeps a pretrained image encoder frozen and trains only the text encoder.

[![Paper]](https://arxiv.org/abs/2111.07991) [![Code]](https://github.com/google-research/big_vision)

#### BASIC (2021)

Scales data, model size and batch size together for contrastive training.

[![Paper]](https://arxiv.org/abs/2111.10050)

#### SLIP (2021)

Combines CLIP training with a self-supervised image loss.

[![Paper]](https://arxiv.org/abs/2112.12750) [![Archived code]](https://github.com/facebookresearch/SLIP) [![Weights on GitHub]](https://github.com/facebookresearch/SLIP#results-and-pre-trained-models)

#### BLIP (2022)

Generates captions for web images, filters out the noisy ones and trains one model for retrieval and captioning.

[![Paper]](https://arxiv.org/abs/2201.12086) [![Archived code]](https://github.com/salesforce/BLIP) [![Weights]](https://huggingface.co/Salesforce/blip-itm-base-coco)

#### CoCa (2022)

An image-text encoder-decoder trained with contrastive and captioning losses together.

[![Paper]](https://arxiv.org/abs/2205.01917)

#### FLIP (2022)

Speeds up CLIP training by removing a large share of the image patches.

[![Paper]](https://arxiv.org/abs/2212.00794) [![Archived code]](https://github.com/facebookresearch/flip) [![Weights on GitHub]](https://github.com/facebookresearch/flip#results-and-pre-trained-flip-models)

#### OpenCLIP (2022)

Reproducible scaling laws for CLIP, measured on public LAION data.

[![Paper]](https://arxiv.org/abs/2212.07143) [![Code]](https://github.com/mlfoundations/open_clip) [![Weights]](https://huggingface.co/laion/CLIP-ViT-bigG-14-laion2B-39B-b160k)

#### SigLIP (2023)

Replaces CLIP's softmax loss with a pairwise sigmoid loss that also works well at small batch sizes.

[![Paper]](https://arxiv.org/abs/2303.15343) [![Code]](https://github.com/google-research/big_vision) [![Weights]](https://huggingface.co/google/siglip-so400m-patch14-384)

#### EVA-CLIP (2023)

Better initialization, optimization and augmentation for training large CLIP models.

[![Paper]](https://arxiv.org/abs/2303.15389) [![Code]](https://github.com/baaivision/EVA)

#### ImageBind (2023)

One embedding space for images, text, audio, depth, thermal and IMU data. Every training pair includes an image or video.

[![Paper]](https://arxiv.org/abs/2305.05665) [![Code]](https://github.com/facebookresearch/ImageBind) [![Weights on GitHub]](https://github.com/facebookresearch/ImageBind#imagebind-model)

#### CLIPA (2023)

Finds that the larger the encoder, the shorter the image and text sequences it can be trained on.

[![Paper]](https://arxiv.org/abs/2305.07017) [![Code]](https://github.com/UCSC-VLAA/CLIPA)

#### CapPa (2023)

Pretrains by captioning alone and performs on par with contrastive training.

[![Paper]](https://arxiv.org/abs/2306.07915) [![Code]](https://github.com/google-research/big_vision)

#### CLIPA-v2 (2023)

Extends short-sequence training to fine-tuning and scales the recipe to ViT-H/14.

[![Paper]](https://arxiv.org/abs/2306.15658) [![Code]](https://github.com/UCSC-VLAA/CLIPA) [![Weights]](https://huggingface.co/UCSC-VLAA/ViT-H-14-CLIPA-336-datacomp1B)

#### MetaCLIP (2023)

Works out how CLIP's training data was curated and publishes the method.

[![Paper]](https://arxiv.org/abs/2309.16671) [![Code]](https://github.com/facebookresearch/MetaCLIP) [![Weights]](https://huggingface.co/facebook/metaclip-h14-fullcc2.5b)

#### DFN (2023)

Trains a separate network to filter the data used for CLIP.

[![Paper]](https://arxiv.org/abs/2309.17425) [![Weights]](https://huggingface.co/apple/DFN5B-CLIP-ViT-H-14-378)

#### SILC (2023)

Adds local-to-global self-distillation to CLIP for better dense features.

[![Paper]](https://arxiv.org/abs/2310.13355)

#### EVA-CLIP-18B (2024)

Scales an open CLIP model to 18B parameters.

[![Paper]](https://arxiv.org/abs/2402.04252) [![Code]](https://github.com/baaivision/EVA) [![Weights]](https://huggingface.co/BAAI/EVA-CLIP-18B)

#### Long-CLIP (2024)

Raises CLIP's 77-token text limit to support long captions.

[![Paper]](https://arxiv.org/abs/2403.15378) [![Code]](https://github.com/beichenzbc/Long-CLIP) [![Weights]](https://huggingface.co/BeichenZhang/LongCLIP-L)

#### LocCa (2024)

Captioning pretraining that also predicts bounding box coordinates.

[![Paper]](https://arxiv.org/abs/2403.19596)

#### ViTamin (2024)

A hybrid convolution-transformer backbone designed for vision-language training.

[![Paper]](https://arxiv.org/abs/2404.02132) [![Code]](https://github.com/Beckschen/ViTamin) [![Weights]](https://huggingface.co/jienengchen/ViTamin-XL-384px)

#### CLOC (2024)

Adds a region-text contrastive loss to CLIP for better localization.

[![Paper]](https://arxiv.org/abs/2410.02746)

#### TIPS (2024)

Combines image-text training with masked image modeling for spatially aware features.

[![Paper]](https://arxiv.org/abs/2410.16512) [![Code]](https://github.com/google-deepmind/tips) [![Weights]](https://huggingface.co/google/tipsv1-g14)

#### SuperClass (2024)

Uses caption tokens directly as classification labels and needs no text encoder.

[![Paper]](https://arxiv.org/abs/2411.03313) [![Code]](https://github.com/x-cls/superclass)

#### LLM2CLIP (2024)

Pairs CLIP's vision encoder with a language model adapted to produce text embeddings. Handles longer, more complex captions.

[![Paper]](https://arxiv.org/abs/2411.04997) [![Code]](https://github.com/microsoft/LLM2CLIP) [![Weights]](https://huggingface.co/microsoft/LLM2CLIP-Openai-L-14-336)

#### AIMv2 (2024)

Pairs the encoder with an autoregressive decoder that generates image patches and text tokens.

[![Paper]](https://arxiv.org/abs/2411.14402) [![Code]](https://github.com/apple-aiml-research/ml-aim) [![Weights]](https://huggingface.co/apple/aimv2-large-patch14-224)

#### CLIPS (2024)

Trains on synthetic captions. Using only part of each caption works better than the full text.

[![Paper]](https://arxiv.org/abs/2411.16828) [![Code]](https://github.com/UCSC-VLAA/CLIPS) [![Weights]](https://huggingface.co/UCSC-VLAA/ViT-H-14-CLIPS-224-Recap-DataComp-1B)

#### dino.txt (2024)

Trains a text encoder to match frozen DINOv2 features at both image and patch level.

[![Paper]](https://arxiv.org/abs/2412.16334) [![Code]](https://github.com/facebookresearch/dinov2) [![Weights on GitHub]](https://github.com/facebookresearch/dinov2#pretrained-heads---zero-shot-tasks-with-dinotxt)

#### SigLIP 2 (2025)

Adds captioning, self-distillation, masked prediction and multilingual data to SigLIP. NaFlex variants keep the native aspect ratio.

[![Paper]](https://arxiv.org/abs/2502.14786) [![Code]](https://github.com/google-research/big_vision) [![Weights]](https://huggingface.co/google/siglip2-so400m-patch14-384)

#### TULIP (2025)

A drop-in CLIP replacement trained with extra image-image, text-text and reconstruction losses.

[![Paper]](https://arxiv.org/abs/2503.15485) [![Code]](https://github.com/tulip-berkeley/open_clip) [![Weights on GitHub]](https://github.com/tulip-berkeley/open_clip#model-checkpoints)

#### Perception Encoder (2025)

Shows that the best features of a contrastive model are in its intermediate layers. Comes with versions tuned for language models and dense prediction.

[![Paper]](https://arxiv.org/abs/2504.13181) [![Code]](https://github.com/facebookresearch/perception_models) [![Weights]](https://huggingface.co/facebook/PE-Core-L14-336)

#### OpenVision (2025)

Fully open encoders in sizes from 5.9M to 632M parameters.

[![Paper]](https://arxiv.org/abs/2505.04601) [![Code]](https://github.com/UCSC-VLAA/OpenVision) [![Weights]](https://huggingface.co/UCSC-VLAA/openvision-vit-large-patch14-224)

#### FG-CLIP (2025)

Trains on long captions, region annotations and hard negatives for fine-grained alignment.

[![Paper]](https://arxiv.org/abs/2505.05071) [![Code]](https://github.com/360CVGroup/FG-CLIP) [![Weights]](https://huggingface.co/qihoo360/fg-clip-large)

#### MetaCLIP 2 (2025)

Trains CLIP from scratch on web data in many languages without losing accuracy in English.

[![Paper]](https://arxiv.org/abs/2507.22062) [![Code]](https://github.com/facebookresearch/MetaCLIP) [![Weights]](https://huggingface.co/facebook/metaclip-2-worldwide-giant)

#### OpenVision 2 (2025)

Drops the text encoder and contrastive loss and trains with captioning only.

[![Paper]](https://arxiv.org/abs/2509.01644) [![Code]](https://github.com/UCSC-VLAA/OpenVision) [![Weights]](https://huggingface.co/UCSC-VLAA/openvision2-vit-large-patch14-224-vision-only)

#### FG-CLIP 2 (2025)

A bilingual English and Chinese model for fine-grained alignment.

[![Paper]](https://arxiv.org/abs/2510.10921) [![Code]](https://github.com/360CVGroup/FG-CLIP) [![Weights]](https://huggingface.co/qihoo360/fg-clip2-base)

#### OpenVision 3 (2026)

Trains a ViT on VAE latents with reconstruction, captioning and contrastive losses, for both understanding and generation.

[![Paper]](https://arxiv.org/abs/2601.15369) [![Code]](https://github.com/UCSC-VLAA/OpenVision) [![Weights]](https://huggingface.co/UCSC-VLAA/openvision3-vit-large-patch2-32)

#### TIPSv2 (2026)

Uses patch-level distillation and a modified iBOT loss to align patches with text.

[![Paper]](https://arxiv.org/abs/2604.12012) [![Code]](https://github.com/google-deepmind/tips) [![Weights]](https://huggingface.co/google/tipsv2-b14)

#### GenLIP (2026)

Trains a ViT to predict caption tokens directly, without a contrastive loss or a separate text decoder.

[![Paper]](https://arxiv.org/abs/2605.00809) [![Code]](https://github.com/YanFangCS/GenLIP) [![Weights]](https://huggingface.co/YanFang/GenLIP-So16-224)

#### LeVLJEPA (2026)

Vision-language pretraining by cross-modal prediction, without negative pairs.

[![Paper]](https://arxiv.org/abs/2607.00784) [![Code]](https://github.com/MLO-lab/LeVLJEPA) [![Weights]](https://huggingface.co/lukaskuhn/LeVLJEPA-ViT-B-DataComp-200k)

#### Clipstral (2026)

A 1.2B dual encoder for images, video and multilingual text at native resolution. Released as Mistral Multimodal Embed 1B.

[![Paper]](https://arxiv.org/abs/2611.40240) [![Code]](https://github.com/mistral/mistral-multimodal-embed) [![Weights]](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B)

#### SdLIP (2026)

Aligns a small set of extra tokens with captions and keeps the patch tokens for spatial detail.

[![Paper]](https://arxiv.org/abs/2612.02243) [![Code]](https://github.com/hku-sail/SdLIP) [![Weights]](https://huggingface.co/almoonysl/SdLIP-300M-256px-pretrain)

## Self-Supervised Encoders

Encoders trained without captions or labels. Their patch features work well for segmentation, depth estimation and matching.

### Contrastive and Self-Distillation

#### MoCo (2019)

Contrastive learning with a momentum encoder and a queue of negatives.

[![Paper]](https://arxiv.org/abs/1911.05722) [![Archived code]](https://github.com/facebookresearch/moco)

#### SimCLR (2020)

A simple contrastive framework built on strong augmentation and a projection head.

[![Paper]](https://arxiv.org/abs/2002.05709) [![Archived code]](https://github.com/google-research/simclr)

#### BYOL (2020)

Predicts the features of a slowly updated copy of the network, without negative pairs.

[![Paper]](https://arxiv.org/abs/2006.07733) [![Code]](https://github.com/google-deepmind/deepmind-research/tree/master/byol) [![Weights on GitHub]](https://github.com/google-deepmind/deepmind-research/tree/master/byol#pretraining)

#### SwAV (2020)

Predicts the cluster assignment of one view from another. Introduced multi-crop augmentation.

[![Paper]](https://arxiv.org/abs/2006.09882) [![Archived code]](https://github.com/facebookresearch/swav) [![Weights on GitHub]](https://github.com/facebookresearch/swav#model-zoo)

#### SimSiam (2020)

A Siamese network without negative pairs, large batches or a momentum encoder. A stop-gradient prevents collapse.

[![Paper]](https://arxiv.org/abs/2011.10566) [![Archived code]](https://github.com/facebookresearch/simsiam)

#### Barlow Twins (2021)

Avoids collapse by reducing redundancy between embedding dimensions.

[![Paper]](https://arxiv.org/abs/2103.03230) [![Archived code]](https://github.com/facebookresearch/barlowtwins) [![Weights on GitHub]](https://github.com/facebookresearch/barlowtwins#pretrained-model)

#### MoCo v3 (2021)

Studies training instability in self-supervised ViTs and how to reduce it.

[![Paper]](https://arxiv.org/abs/2104.02057) [![Archived code]](https://github.com/facebookresearch/moco-v3)

#### DINO (2021)

Self-distillation with no labels. Its attention maps reveal object boundaries.

[![Paper]](https://arxiv.org/abs/2104.14294) [![Archived code]](https://github.com/facebookresearch/dino) [![Weights]](https://huggingface.co/facebook/dino-vitb16)

#### VICReg (2021)

A loss with separate variance, invariance and covariance terms that prevents collapse.

[![Paper]](https://arxiv.org/abs/2105.04906) [![Archived code]](https://github.com/facebookresearch/vicreg) [![Weights on GitHub]](https://github.com/facebookresearch/vicreg#pre-trained-models)

#### DINOv2 (2023)

General-purpose features trained on 142M curated images.

[![Paper]](https://arxiv.org/abs/2304.07193) [![Code]](https://github.com/facebookresearch/dinov2) [![Weights]](https://huggingface.co/facebook/dinov2-giant)

#### Registers (2023)

Adds extra input tokens that remove artifacts from ViT feature maps.

[![Paper]](https://arxiv.org/abs/2309.16588) [![Code]](https://github.com/facebookresearch/dinov2) [![Weights]](https://huggingface.co/facebook/dinov2-with-registers-giant)

#### Test-Time Registers (2025)

Removes feature map artifacts from existing ViTs without retraining.

[![Paper]](https://arxiv.org/abs/2506.08010) [![Code]](https://github.com/nickjiang2378/test-time-registers) [![Weights]](https://huggingface.co/amildravid4292/clip-vitb16-test-time-registers)

#### Franca (2025)

Fully open data, code and weights, with a clustering head built on nested Matryoshka representations.

[![Paper]](https://arxiv.org/abs/2507.14137) [![Code]](https://github.com/valeoai/Franca) [![Weights on GitHub]](https://github.com/valeoai/Franca#pretrained-models)

#### DINOv3 (2025)

Scales self-supervised training to 7B parameters. Gram anchoring keeps dense features from degrading during long training.

[![Paper]](https://arxiv.org/abs/2508.10104) [![Code]](https://github.com/facebookresearch/dinov3) [![Gated weights]](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)

#### JEM (2026)

Aligns matching patch features across views, with an objective derived from information theory.

[![Paper]](https://arxiv.org/abs/2610.10013)

### Masked and Predictive

#### BEiT (2021)

Predicts discrete visual tokens for masked patches, in the style of BERT.

[![Paper]](https://arxiv.org/abs/2106.08254) [![Code]](https://github.com/microsoft/unilm) [![Weights]](https://huggingface.co/microsoft/beit-base-patch16-224-pt22k)

#### MAE (2021)

Masks 75% of the image and reconstructs the pixels with a light decoder.

[![Paper]](https://arxiv.org/abs/2111.06377) [![Archived code]](https://github.com/facebookresearch/mae) [![Weights]](https://huggingface.co/facebook/vit-mae-base)

#### iBOT (2021)

Masked image modeling with self-distillation and a tokenizer learned online.

[![Paper]](https://arxiv.org/abs/2111.07832) [![Archived code]](https://github.com/bytedance/ibot) [![Weights on GitHub]](https://github.com/bytedance/ibot#pre-trained-models)

#### SimMIM (2021)

Masked image modeling reduced to raw pixel regression with a simple head.

[![Paper]](https://arxiv.org/abs/2111.09886) [![Archived code]](https://github.com/microsoft/SimMIM) [![Weights]](https://huggingface.co/microsoft/swin-base-simmim-window6-192)

#### MaskFeat (2021)

Predicts HOG features of masked regions instead of pixels.

[![Paper]](https://arxiv.org/abs/2112.09133) [![Code]](https://github.com/facebookresearch/SlowFast)

#### data2vec (2022)

One self-supervised objective for vision, speech and language.

[![Paper]](https://arxiv.org/abs/2202.03555) [![Archived code]](https://github.com/facebookresearch/fairseq) [![Weights]](https://huggingface.co/facebook/data2vec-vision-base)

#### MSN (2022)

Matches the representation of a masked view to that of the full image. Works well with few labels.

[![Paper]](https://arxiv.org/abs/2204.07141) [![Archived code]](https://github.com/facebookresearch/msn) [![Weights]](https://huggingface.co/facebook/vit-msn-large)

#### BEiT v2 (2022)

Trains a semantic visual tokenizer as a better target for masked image modeling.

[![Paper]](https://arxiv.org/abs/2208.06366) [![Code]](https://github.com/microsoft/unilm)

#### EVA (2022)

A 1B-parameter ViT trained to reconstruct the CLIP features of masked patches.

[![Paper]](https://arxiv.org/abs/2211.07636) [![Code]](https://github.com/baaivision/EVA)

#### I-JEPA (2023)

Predicts the representations of missing image blocks rather than their pixels.

[![Paper]](https://arxiv.org/abs/2301.08243) [![Archived code]](https://github.com/facebookresearch/ijepa) [![Weights]](https://huggingface.co/facebook/ijepa_vith14_1k)

#### EVA-02 (2023)

An updated transformer design pretrained to reconstruct CLIP features.

[![Paper]](https://arxiv.org/abs/2303.11331) [![Code]](https://github.com/baaivision/EVA)

#### AIM (2024)

Autoregressive pretraining that predicts image patches in order, like a language model.

[![Paper]](https://arxiv.org/abs/2401.08541) [![Code]](https://github.com/apple-aiml-research/ml-aim) [![Weights]](https://huggingface.co/apple/AIM-7B)

#### CAPI (2025)

Predicts the cluster assignments of masked patches.

[![Paper]](https://arxiv.org/abs/2502.08769) [![Code]](https://github.com/facebookresearch/capi) [![Weights on GitHub]](https://github.com/facebookresearch/capi#pretrained-models)

#### Web-SSL (2025)

Trains self-supervised models on the same web data as CLIP and matches it on visual question answering.

[![Paper]](https://arxiv.org/abs/2504.01017) [![Code]](https://github.com/facebookresearch/webssl) [![Weights]](https://huggingface.co/facebook/webssl-dino7b-full8b-518)

#### LeJEPA (2025)

Develops a theory of JEPAs and a single regularizer, SIGReg, that replaces common training heuristics.

[![Paper]](https://arxiv.org/abs/2511.08544) [![Code]](https://github.com/galilai-group/lejepa)

#### Pixio (2025)

An updated MAE with a harder pretraining task, trained on 2B web images.

[![Paper]](https://arxiv.org/abs/2512.15715) [![Code]](https://github.com/facebookresearch/pixio) [![Gated weights]](https://huggingface.co/facebook/pixio-vith16)

#### NEPA (2025)

Predicts the next patch embedding with a causal transformer. No pixel reconstruction, discrete tokens or contrastive loss.

[![Paper]](https://arxiv.org/abs/2512.16922) [![Code]](https://github.com/SihanXU/nepa) [![Weights]](https://huggingface.co/SixAILab/nepa-large-patch14-224)

#### LingBot-Vision (2026)

Learns image boundaries and uses them as masked targets, aimed at depth estimation and other dense tasks.

[![Paper]](https://arxiv.org/abs/2607.05247) [![Code]](https://github.com/robbyant/lingbot-vision) [![Weights]](https://huggingface.co/robbyant/lingbot-vision-vit-large)

## Multi-Teacher Encoders

Encoders distilled from several pretrained models, such as CLIP, DINOv2 and SAM.

#### SAM-CLIP (2023)

Merges SAM and CLIP into a single backbone.

[![Paper]](https://arxiv.org/abs/2310.15308)

#### AM-RADIO (2023)

Distills CLIP, DINOv2 and SAM into one model.

[![Paper]](https://arxiv.org/abs/2312.06709) [![Code]](https://github.com/NVlabs/RADIO) [![Weights]](https://huggingface.co/nvidia/RADIO)

#### Theia (2024)

Distills several vision models into a compact encoder for robot learning.

[![Paper]](https://arxiv.org/abs/2407.20179) [![Code]](https://github.com/rai-opensource/theia) [![Weights]](https://huggingface.co/theaiinstitute/theia-base-patch16-224-cdiv)

#### UNIC (2024)

Multi-teacher distillation for classification, with teacher dropping to balance each teacher's influence.

[![Paper]](https://arxiv.org/abs/2408.05088) [![Code]](https://github.com/naver/unic)

#### RADIOv2.5 (2024)

Fixes feature shifts between resolutions and balances the teacher losses.

[![Paper]](https://arxiv.org/abs/2412.07679) [![Code]](https://github.com/NVlabs/RADIO)

#### DUNE (2025)

Distills one encoder from both 2D and 3D teachers.

[![Paper]](https://arxiv.org/abs/2503.14405) [![Code]](https://github.com/naver/dune) [![Weights on GitHub]](https://github.com/naver/dune#pre-trained-models)

#### SigLino (2025)

Distills SigLIP 2 and DINOv3 together into dense and mixture-of-experts students.

[![Paper]](https://arxiv.org/abs/2512.20157) [![Code]](https://github.com/tiiuae/siglino) [![Weights]](https://huggingface.co/tiiuae/siglino-0.6B)

#### C-RADIOv4 (2026)

Distilled from SigLIP 2, DINOv3 and SAM 3, with better any-resolution support.

[![Paper]](https://arxiv.org/abs/2601.17237) [![Code]](https://github.com/NVlabs/RADIO) [![Weights]](https://huggingface.co/nvidia/C-RADIOv4-H)

## Backbone Architectures

Architectures that vision encoders are built on.

#### ResNet (2015)

Residual connections that made very deep networks trainable.

[![Paper]](https://arxiv.org/abs/1512.03385) [![Code]](https://github.com/KaimingHe/deep-residual-networks)

#### DenseNet (2016)

Connects every layer in a block to all the layers after it.

[![Paper]](https://arxiv.org/abs/1608.06993) [![Code]](https://github.com/liuzhuang13/DenseNet)

#### BiT (2019)

Large ResNets with group normalization and weight standardization, pretrained for transfer to small datasets.

[![Paper]](https://arxiv.org/abs/1912.11370) [![Archived code]](https://github.com/google-research/big_transfer) [![Weights]](https://huggingface.co/google/bit-50)

#### ViT (2020)

Splits an image into patches and processes them with a standard transformer.

[![Paper]](https://arxiv.org/abs/2010.11929) [![Code]](https://github.com/google-research/vision_transformer) [![Weights]](https://huggingface.co/google/vit-base-patch16-224)

#### DeiT (2020)

Trains ViTs on ImageNet alone with the help of a distillation token.

[![Paper]](https://arxiv.org/abs/2012.12877) [![Archived code]](https://github.com/facebookresearch/deit) [![Weights]](https://huggingface.co/facebook/deit-base-distilled-patch16-224)

#### PVT (2021)

A convolution-free pyramid transformer for detection and segmentation.

[![Paper]](https://arxiv.org/abs/2102.12122) [![Code]](https://github.com/whai362/PVT)

#### Swin Transformer (2021)

A hierarchical transformer with attention in shifted local windows.

[![Paper]](https://arxiv.org/abs/2103.14030) [![Archived code]](https://github.com/microsoft/Swin-Transformer) [![Weights]](https://huggingface.co/microsoft/swin-large-patch4-window7-224)

#### CoAtNet (2021)

Stacks convolution and attention stages in one network.

[![Paper]](https://arxiv.org/abs/2106.04803)

#### AugReg (2021)

Studies how data size, augmentation and regularization trade off when training ViTs.

[![Paper]](https://arxiv.org/abs/2106.10270) [![Code]](https://github.com/google-research/vision_transformer)

#### Swin V2 (2021)

Scales Swin to 3B parameters and 1,536-pixel images.

[![Paper]](https://arxiv.org/abs/2111.09883) [![Archived code]](https://github.com/microsoft/Swin-Transformer) [![Weights]](https://huggingface.co/microsoft/swinv2-tiny-patch4-window16-256)

#### ConvNeXt (2022)

A pure convolutional network modernized with design choices from ViTs.

[![Paper]](https://arxiv.org/abs/2201.03545) [![Archived code]](https://github.com/facebookresearch/ConvNeXt) [![Weights]](https://huggingface.co/facebook/convnext-base-224)

#### ViTDet (2022)

Shows that a plain, non-hierarchical ViT works well for object detection.

[![Paper]](https://arxiv.org/abs/2203.16527) [![Code]](https://github.com/facebookresearch/detectron2)

#### MaxViT (2022)

Alternates local block attention with global grid attention.

[![Paper]](https://arxiv.org/abs/2204.01697) [![Archived code]](https://github.com/google-research/maxvit)

#### DeiT III (2022)

A simpler supervised training recipe that brings plain ViTs level with newer architectures.

[![Paper]](https://arxiv.org/abs/2204.07118) [![Archived code]](https://github.com/facebookresearch/deit)

#### InternImage (2022)

A large convolutional model built on deformable convolutions.

[![Paper]](https://arxiv.org/abs/2211.05778) [![Code]](https://github.com/OpenGVLab/InternImage) [![Weights]](https://huggingface.co/OpenGVLab/internimage_l_22k_384)

#### FlexiViT (2022)

One set of weights that works across many patch sizes.

[![Paper]](https://arxiv.org/abs/2212.08013) [![Code]](https://github.com/google-research/big_vision)

#### ConvNeXt V2 (2023)

Redesigns ConvNeXt for masked autoencoder pretraining.

[![Paper]](https://arxiv.org/abs/2301.00808) [![Archived code]](https://github.com/facebookresearch/ConvNeXt-V2) [![Weights]](https://huggingface.co/facebook/convnextv2-base-22k-224)

#### ViT-22B (2023)

A recipe for stable training of a 22B-parameter ViT.

[![Paper]](https://arxiv.org/abs/2302.05442)

#### SoViT (2023)

Uses scaling laws to choose the model shape. SigLIP's So400m comes from here.

[![Paper]](https://arxiv.org/abs/2305.13035) [![Code]](https://github.com/google-research/big_vision)

#### Hiera (2023)

A hierarchical transformer stripped down to the basics and pretrained with MAE. Used in SAM 2.

[![Paper]](https://arxiv.org/abs/2306.00989) [![Code]](https://github.com/facebookresearch/hiera) [![Weights]](https://huggingface.co/facebook/hiera-base-224-hf)

#### NaViT (2023)

Packs images of any resolution and aspect ratio into one training sequence.

[![Paper]](https://arxiv.org/abs/2307.06304)

#### Vision Mamba (2024)

A vision backbone built on bidirectional state space models.

[![Paper]](https://arxiv.org/abs/2401.09417) [![Code]](https://github.com/hustvl/Vim) [![Weights]](https://huggingface.co/hustvl/Vim-tiny)

#### VMamba (2024)

A state space backbone that scans the image along four directions.

[![Paper]](https://arxiv.org/abs/2401.10166) [![Code]](https://github.com/MzeroMiko/VMamba)

#### MambaVision (2024)

A hybrid backbone with Mamba blocks first and self-attention in the final layers.

[![Paper]](https://arxiv.org/abs/2407.08083) [![Code]](https://github.com/NVlabs/MambaVision) [![Weights]](https://huggingface.co/nvidia/MambaVision-T-1K)

#### ViT-5 (2026)

Updates the plain ViT with changes to normalization, activation, position encoding and gating from the past five years.

[![Paper]](https://arxiv.org/abs/2602.08071) [![Code]](https://github.com/wangf3014/ViT-5) [![Weights]](https://huggingface.co/FengWang3211/ViT-5)

#### CanViT (2026)

Processes a scene as a series of glimpses and stores them in a shared scene-wide canvas.

[![Paper]](https://arxiv.org/abs/2603.22570) [![Code]](https://github.com/m2b3/CanViT) [![Weights]](https://huggingface.co/canvit/canvitb16-add-vpe-pretrain-g128px-s512px-in1k-dv3b16-2026-06-22)

### Efficient and On-Device

Small or fast encoders for phones, edge devices and real-time use.

#### MobileNetV2 (2018)

Inverted residual blocks with linear bottlenecks, designed for low memory use on phones.

[![Paper]](https://arxiv.org/abs/1801.04381) [![Code]](https://github.com/tensorflow/models/tree/master/research/slim/nets/mobilenet)

#### EfficientNet (2019)

Scales network depth, width and input resolution together.

[![Paper]](https://arxiv.org/abs/1905.11946) [![Code]](https://github.com/tensorflow/tpu/tree/master/models/official/efficientnet) [![Weights]](https://huggingface.co/google/efficientnet-b0)

#### EfficientNetV2 (2021)

Smaller networks that train faster, found with architecture search and trained on progressively larger images.

[![Paper]](https://arxiv.org/abs/2104.00298) [![Archived code]](https://github.com/google/automl/tree/master/efficientnetv2) [![Weights]](https://huggingface.co/timm/tf_efficientnetv2_s.in21k_ft_in1k)

#### MobileViT (2021)

A lightweight hybrid of convolutions and transformers for mobile devices.

[![Paper]](https://arxiv.org/abs/2110.02178) [![Code]](https://github.com/apple-aiml-research/ml-cvnets) [![Weights]](https://huggingface.co/apple/mobilevit-small)

#### EfficientViT (2022)

Multi-scale linear attention for fast high-resolution dense prediction.

[![Paper]](https://arxiv.org/abs/2205.14756) [![Code]](https://github.com/mit-han-lab/efficientvit) [![Weights]](https://huggingface.co/han-cai/efficientvit-cls)

#### EfficientFormer (2022)

A pure transformer designed around latency measured on a phone.

[![Paper]](https://arxiv.org/abs/2206.01191) [![Code]](https://github.com/snap-research/EfficientFormer) [![Weights]](https://huggingface.co/snap-research/efficientformer-l1-300)

#### TinyViT (2022)

Small transformers distilled from large models during pretraining.

[![Paper]](https://arxiv.org/abs/2207.10666) [![Archived code]](https://github.com/microsoft/Cream)

#### ToMe (2022)

Speeds up existing ViTs by merging similar tokens, without retraining.

[![Paper]](https://arxiv.org/abs/2210.09461) [![Archived code]](https://github.com/facebookresearch/ToMe)

#### FastViT (2023)

A hybrid network that merges its training-time branches for faster inference.

[![Paper]](https://arxiv.org/abs/2303.14189) [![Code]](https://github.com/apple-aiml-research/ml-fastvit) [![Weights on GitHub]](https://github.com/apple-aiml-research/ml-fastvit#fastvit-model-zoo)

#### RepViT (2023)

A mobile CNN that borrows design choices from lightweight ViTs.

[![Paper]](https://arxiv.org/abs/2307.09283) [![Code]](https://github.com/THU-MIG/RepViT) [![Weights on GitHub]](https://github.com/THU-MIG/RepViT#repvit-revisiting--mobile-cnn-from-vit-perspective)

#### TinyCLIP (2023)

Compresses CLIP by inheriting part of its weights and imitating its image-text similarity scores.

[![Paper]](https://arxiv.org/abs/2309.12314) [![Archived code]](https://github.com/microsoft/Cream) [![Weights]](https://huggingface.co/wkcn/TinyCLIP-ViT-39M-16-Text-19M-YFCC15M)

#### MobileCLIP (2023)

Low-latency CLIP models trained on a dataset that stores captions and embeddings from larger models.

[![Paper]](https://arxiv.org/abs/2311.17049) [![Code]](https://github.com/apple-aiml-research/ml-mobileclip) [![Weights]](https://huggingface.co/apple/MobileCLIP-S2-OpenCLIP)

#### MobileNetV4 (2024)

Combines a universal inverted bottleneck block with architecture search. Runs fast on phone CPUs, GPUs and accelerators.

[![Paper]](https://arxiv.org/abs/2404.10518) [![Code]](https://github.com/tensorflow/models/blob/master/official/vision/modeling/backbones/mobilenet.py)

#### FastVLM (2024)

Introduces FastViTHD, a hybrid encoder that outputs fewer tokens at high resolution.

[![Paper]](https://arxiv.org/abs/2412.13303) [![Code]](https://github.com/apple-aiml-research/ml-fastvlm) [![Weights]](https://huggingface.co/apple/FastVLM-0.5B)

#### MobileCLIP2 (2025)

Improves MobileCLIP with better teachers and captions.

[![Paper]](https://arxiv.org/abs/2508.20691) [![Code]](https://github.com/apple-aiml-research/ml-mobileclip) [![Weights]](https://huggingface.co/apple/MobileCLIP2-S0)

#### EUPE (2026)

Distills several expert encoders into a large proxy teacher, then into one small encoder.

[![Paper]](https://arxiv.org/abs/2603.22387) [![Code]](https://github.com/facebookresearch/EUPE) [![Weights]](https://huggingface.co/facebook/EUPE-ViT-B)

## Spatial and Video Encoders

### Segmentation, Geometry and Humans

Models that predict masks, depth, 3D structure or human pose.

#### CroCo v2 (2022)

Learns 3D structure by completing one view of a scene from another.

[![Paper]](https://arxiv.org/abs/2211.10408) [![Code]](https://github.com/naver/croco) [![Weights on GitHub]](https://github.com/naver/croco#preparation)

#### SAM (2023)

Promptable segmentation with a heavy image encoder that runs once per image.

[![Paper]](https://arxiv.org/abs/2304.02643) [![Code]](https://github.com/facebookresearch/segment-anything) [![Weights]](https://huggingface.co/facebook/sam-vit-huge)

#### DUSt3R (2023)

Predicts a 3D point for every pixel in a pair of images, without known camera parameters.

[![Paper]](https://arxiv.org/abs/2312.14132) [![Code]](https://github.com/naver/dust3r) [![Weights]](https://huggingface.co/naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt)

#### Depth Anything V2 (2024)

Trains a DINOv2-based depth estimator with synthetic labels and pseudo-labeled real images.

[![Paper]](https://arxiv.org/abs/2406.09414) [![Code]](https://github.com/DepthAnything/Depth-Anything-V2) [![Weights]](https://huggingface.co/depth-anything/Depth-Anything-V2-Small)

#### MASt3R (2024)

Adds a local feature head to DUSt3R for image matching.

[![Paper]](https://arxiv.org/abs/2406.09756) [![Code]](https://github.com/naver/mast3r) [![Weights]](https://huggingface.co/naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric)

#### SAM 2 (2024)

Extends promptable segmentation to video with a Hiera encoder and streaming memory.

[![Paper]](https://arxiv.org/abs/2408.00714) [![Code]](https://github.com/facebookresearch/sam2) [![Weights]](https://huggingface.co/facebook/sam2-hiera-large)

#### Sapiens (2024)

ViTs pretrained on 300M images of people at 1024-pixel resolution.

[![Paper]](https://arxiv.org/abs/2408.12569) [![Code]](https://github.com/facebookresearch/sapiens) [![Weights]](https://huggingface.co/facebook/sapiens-pretrain-1b)

#### VGGT (2025)

Predicts camera parameters, depth, 3D points and tracks across views in one forward pass.

[![Paper]](https://arxiv.org/abs/2503.11651) [![Code]](https://github.com/facebookresearch/vggt) [![Weights]](https://huggingface.co/facebook/VGGT-1B)

#### Depth Anything 3 (2025)

Predicts depth and camera rays from any number of views with a plain transformer. Camera poses are optional.

[![Paper]](https://arxiv.org/abs/2511.10647) [![Code]](https://github.com/ByteDance-Seed/Depth-Anything-3) [![Weights]](https://huggingface.co/depth-anything/DA3-BASE)

#### SAM 3 (2025)

Detects, segments and tracks every instance of a concept given as a short phrase or an example image.

[![Paper]](https://arxiv.org/abs/2511.16719) [![Code]](https://github.com/facebookresearch/sam3) [![Gated weights]](https://huggingface.co/facebook/sam3)

#### E-RayZer (2025)

Learns 3D features without labels by predicting cameras and 3D Gaussians and rendering the views back.

[![Paper]](https://arxiv.org/abs/2512.10950) [![Code]](https://github.com/QitaoZhao/E-RayZer) [![Weights]](https://huggingface.co/qitaoz/E-RayZer)

#### Sapiens2 (2026)

Scales Sapiens to 1B images and 5B parameters and adds a contrastive objective.

[![Paper]](https://arxiv.org/abs/2604.21681) [![Code]](https://github.com/facebookresearch/sapiens2) [![Weights]](https://huggingface.co/facebook/sapiens2-pretrain-1b)

### Video Encoders

Encoders that model time as well as space.

#### SlowFast (2018)

A slow pathway for appearance and a lightweight fast pathway for motion.

[![Paper]](https://arxiv.org/abs/1812.03982) [![Code]](https://github.com/facebookresearch/SlowFast)

#### TimeSformer (2021)

Splits attention into separate temporal and spatial steps.

[![Paper]](https://arxiv.org/abs/2102.05095) [![Archived code]](https://github.com/facebookresearch/TimeSformer) [![Weights]](https://huggingface.co/facebook/timesformer-base-finetuned-k400)

#### ViViT (2021)

Compares several ways to factorize a video transformer over space and time.

[![Paper]](https://arxiv.org/abs/2103.15691) [![Code]](https://github.com/google-research/scenic) [![Weights]](https://huggingface.co/google/vivit-b-16x2-kinetics400)

#### VideoMAE (2022)

Masked autoencoding for video with 90 to 95% of the input masked.

[![Paper]](https://arxiv.org/abs/2203.12602) [![Code]](https://github.com/MCG-NJU/VideoMAE) [![Weights]](https://huggingface.co/MCG-NJU/videomae-base)

#### X-CLIP (2022)

Extends CLIP to action recognition with cross-frame attention and video-specific prompts.

[![Paper]](https://arxiv.org/abs/2208.02816) [![Archived code]](https://github.com/microsoft/VideoX/tree/master/X-CLIP) [![Weights]](https://huggingface.co/microsoft/xclip-base-patch16-zero-shot)

#### VideoMAE V2 (2023)

Scales VideoMAE to a billion parameters by masking the decoder input as well.

[![Paper]](https://arxiv.org/abs/2303.16727) [![Code]](https://github.com/OpenGVLab/VideoMAEv2) [![Weights]](https://huggingface.co/OpenGVLab/VideoMAEv2-giant)

#### LanguageBind (2023)

Aligns video, infrared, depth and audio with a frozen language encoder.

[![Paper]](https://arxiv.org/abs/2310.01852) [![Code]](https://github.com/PKU-YuanGroup/LanguageBind) [![Weights]](https://huggingface.co/LanguageBind/LanguageBind_Video)

#### VideoPrism (2024)

A general video encoder pretrained on 36M captioned videos and 582M clips with noisy text.

[![Paper]](https://arxiv.org/abs/2402.13217) [![Code]](https://github.com/google-deepmind/videoprism) [![Weights]](https://huggingface.co/google/videoprism-base-f16r288)

#### InternVideo2 (2024)

Trains in three stages: masked video modeling, multimodal contrastive learning and next-token prediction.

[![Paper]](https://arxiv.org/abs/2403.15377) [![Code]](https://github.com/OpenGVLab/InternVideo) [![Gated weights]](https://huggingface.co/OpenGVLab/InternVideo2-Stage2_1B-224p-f4)

#### V-JEPA (2024)

Learns video features by predicting masked regions in feature space.

[![Paper]](https://arxiv.org/abs/2404.08471) [![Code]](https://github.com/facebookresearch/jepa) [![Weights on GitHub]](https://github.com/facebookresearch/jepa#pretrained-models)

#### V-JEPA 2 (2025)

Trains V-JEPA on over 1M hours of video and applies it to robot planning.

[![Paper]](https://arxiv.org/abs/2506.09985) [![Code]](https://github.com/facebookresearch/vjepa2) [![Weights]](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256)

#### PE-AV (2025)

Extends Perception Encoder to audio, with joint embeddings for audio, video and text.

[![Paper]](https://arxiv.org/abs/2512.19687) [![Code]](https://github.com/facebookresearch/perception_models) [![Weights]](https://huggingface.co/facebook/pe-av-large)

#### OneVision-Encoder (2026)

Selects patches the way a video codec does and encodes only the 3.1 to 25% that carry the most information.

[![Paper]](https://arxiv.org/abs/2602.08683) [![Code]](https://github.com/EvolvingLMMs-Lab/OneVision-Encoder) [![Weights]](https://huggingface.co/lmms-lab-encoder/onevision-encoder-large)

#### OmniStream (2026)

A causal backbone that processes video frame by frame for perception, reconstruction and action.

[![Paper]](https://arxiv.org/abs/2603.12265) [![Code]](https://github.com/Go2Heart/OmniStream) [![Weights]](https://huggingface.co/StreamFormer/OmniStream)

#### V-JEPA 2.1 (2026)

Applies the predictive loss to visible tokens as well as masked ones, for better dense features.

[![Paper]](https://arxiv.org/abs/2603.14482) [![Code]](https://github.com/facebookresearch/vjepa2) [![Weights on GitHub]](https://github.com/facebookresearch/vjepa2#v-jepa-21-pretrained-checkpoints)

#### Mage-ViT (2026)

Encodes full anchor frames plus only the patches that change between them, based on codec motion vectors and residuals. Trained from scratch without labels.

[![Paper]](https://arxiv.org/abs/2607.24904) [![Code]](https://github.com/microsoft/Mage/tree/main/mage_vl) [![Weights]](https://huggingface.co/microsoft/Mage-ViT)

#### MoE-ViE (2026)

CLIP-style image and video encoders with fine-grained mixture-of-experts layers.

[![Paper]](https://arxiv.org/abs/2608.17402) [![Code]](https://github.com/facebookresearch/moe_vie) [![Weights]](https://huggingface.co/facebook/MoEViE-H14-448)

#### LeVJEPA (2026)

Brings the LeJEPA objective to video. Random token dropping cuts the pretraining cost.

[![Paper]](https://arxiv.org/abs/2608.27395) [![Code]](https://github.com/MLO-lab/LeVJEPA) [![Weights]](https://huggingface.co/galilai-group/LeVJEPA-VideoMix-Large)

#### CoVisco (2026)

Takes codec data as input and condenses each video segment into a few learned tokens.

[![Paper]](https://arxiv.org/abs/2609.39924) [![Code]](https://github.com/ernie-research/CoVisco) [![Weights]](https://huggingface.co/ernie-research/CoVisco-L-14)

#### Ocula (2026)

Chooses where to look next based on what it has already seen. Samples finely near the gaze and coarsely elsewhere.

[![Paper]](https://arxiv.org/abs/2612.02359) [![Code]](https://github.com/hku-sail/Ocula) [![Adapter]](https://huggingface.co/Ocula-ASP/Ocula-Qwen3-VL-4B) [![Base model]](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17)

#### CausalViT (2026)

A causal video encoder that keeps a fixed-size memory of past frames and scales to millions of tokens.

[![Paper]](https://arxiv.org/abs/2612.11463)

### Feature Upsampling

Methods that turn low-resolution encoder features into pixel-level ones.

#### FeatUp (2024)

Uses multiple views of the same image to reconstruct a higher-resolution feature map.

[![Paper]](https://arxiv.org/abs/2403.10516) [![Code]](https://github.com/mhamilton723/FeatUp)

#### FeatSharp (2025)

Combines several views of an image to sharpen features at low cost.

[![Paper]](https://arxiv.org/abs/2502.16025) [![Code]](https://github.com/NVlabs/FeatSharp)

#### LoftUp (2025)

A coordinate-based upsampler that uses the original image as a guide.

[![Paper]](https://arxiv.org/abs/2504.14032) [![Code]](https://github.com/andrehuang/loftup) [![Weights]](https://huggingface.co/haiwen/loftup-dinov2b)

#### JAFAR (2025)

A lightweight attention-based upsampler for any output resolution.

[![Paper]](https://arxiv.org/abs/2506.11136) [![Code]](https://github.com/PaulCouairon/JAFAR) [![Weights on GitHub]](https://github.com/PaulCouairon/JAFAR#-available-models)

#### AnyUp (2025)

Upsamples features from any backbone to any resolution without retraining.

[![Paper]](https://arxiv.org/abs/2510.12764) [![Code]](https://github.com/wimmerth/anyup)

#### NAF (2025)

Upsamples features from any backbone with local attention guided by the input image.

[![Paper]](https://arxiv.org/abs/2511.18452) [![Code]](https://github.com/valeoai/NAF)

## Retrieval and Matching

### Instance and Place Retrieval

Global descriptors for finding the same object or place across changes in viewpoint and lighting.

#### NetVLAD (2015)

A trainable VLAD pooling layer for place recognition.

[![Paper]](https://arxiv.org/abs/1511.07247) [![Code]](https://github.com/Relja/netvlad)

#### GeM (2017)

A trainable pooling layer that generalizes max and average pooling, used for image retrieval.

[![Paper]](https://arxiv.org/abs/1711.02512) [![Code]](https://github.com/filipradenovic/cnnimageretrieval-pytorch)

#### DELG (2020)

Global and local features from a single model, for image retrieval and re-ranking.

[![Paper]](https://arxiv.org/abs/2001.05027) [![Code]](https://github.com/tensorflow/models/tree/master/research/delf) [![Weights on GitHub]](https://github.com/tensorflow/models/tree/master/research/delf#pre-trained-models)

#### AnyLoc (2023)

Place recognition with frozen self-supervised features, without retraining or fine-tuning.

[![Paper]](https://arxiv.org/abs/2308.00688) [![Code]](https://github.com/AnyLoc/AnyLoc)

#### SALAD (2023)

Pools fine-tuned DINOv2 features with optimal transport and discards uninformative patches.

[![Paper]](https://arxiv.org/abs/2311.15937) [![Code]](https://github.com/serizba/salad)

#### MegaLoc (2025)

One global descriptor trained on several datasets for place recognition, landmark retrieval and visual localization.

[![Paper]](https://arxiv.org/abs/2502.17237) [![Code]](https://github.com/gmberton/MegaLoc) [![Weights]](https://huggingface.co/gberton/MegaLoc)

### Local Features

Keypoints and descriptors for matching the same points across photos. [LightGlue](https://github.com/cvg/LightGlue) can match features from SuperPoint, DISK and ALIKED.

#### SuperPoint (2017)

A self-supervised network that detects keypoints and computes their descriptors in one forward pass.

[![Paper]](https://arxiv.org/abs/1712.07629) [![Code]](https://github.com/magicleap/SuperPointPretrainedNetwork) [![Weights on GitHub]](https://github.com/magicleap/SuperPointPretrainedNetwork/blob/master/superpoint_v1.pth)

#### D2-Net (2019)

One CNN that works as both keypoint detector and dense descriptor.

[![Paper]](https://arxiv.org/abs/1905.03561) [![Code]](https://github.com/mihaidusmanu/d2-net) [![Weights on GitHub]](https://github.com/mihaidusmanu/d2-net#downloading-the-models)

#### DISK (2020)

Learns detection and description end to end with reinforcement learning.

[![Paper]](https://arxiv.org/abs/2006.13566) [![Code]](https://github.com/cvlab-epfl/disk) [![Weights on GitHub]](https://github.com/cvlab-epfl/disk/blob/master/depth-save.pth)

#### ALIKED (2023)

Computes descriptors only at keypoints, using sampling positions learned for each one.

[![Paper]](https://arxiv.org/abs/2304.03608) [![Code]](https://github.com/Shiaoming/ALIKED) [![Weights on GitHub]](https://github.com/Shiaoming/ALIKED/tree/main/models)

#### XFeat (2024)

A lightweight CNN for sparse or semi-dense matching on devices with limited compute.

[![Paper]](https://arxiv.org/abs/2404.19174) [![Code]](https://github.com/verlab/accelerated_features) [![Weights on GitHub]](https://github.com/verlab/accelerated_features/blob/main/weights/xfeat.pt)

### Multimodal Retrieval

Embedding models that put images, text and other inputs in one space for search.

#### Nomic Embed Vision (2024)

An image encoder aligned to the embedding space of Nomic Embed Text v1.5.

[![Paper]](https://arxiv.org/abs/2406.18587) [![Weights]](https://huggingface.co/nomic-ai/nomic-embed-vision-v1.5)

#### jina-clip-v2 (2024)

Multilingual image-text embeddings. Vectors can be shortened to save storage.

[![Paper]](https://arxiv.org/abs/2412.08802) [![Weights]](https://huggingface.co/jinaai/jina-clip-v2)

#### VLM2Vec-V2 (2025)

A general embedding model for images, videos and document pages, released with the MMEB-V2 benchmark.

[![Paper]](https://arxiv.org/abs/2507.04590) [![Code]](https://github.com/TIGER-AI-Lab/VLM2Vec) [![Adapter]](https://huggingface.co/VLM2Vec/VLM2Vec-V2.0) [![Base model]](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct)

#### Qwen3-VL-Embedding (2026)

Embeds text, images, document pages and video in one space, with inputs up to 32k tokens.

[![Paper]](https://arxiv.org/abs/2601.04720) [![Code]](https://github.com/QwenLM/Qwen3-VL-Embedding) [![Weights]](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B)

#### EmbeddingGemma 2 (2026)

An open embedding model for text, images, audio and video. Loads only the modality encoders you need.

[![Paper]](https://arxiv.org/abs/2610.37364) [![Weights]](https://huggingface.co/google/embeddinggemma-2)

#### WeMM-Embedding-Omni (2026)

Embeds interleaved text, images, audio and video with sound. Output vectors can be shortened to save index space.

[![Paper]](https://arxiv.org/abs/2612.15097) [![Code]](https://github.com/Tencent/WeMM-Embedding) [![Weights]](https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B)

## Encoders Built for Vision-Language Models

Vision towers designed or adapted for a specific multimodal model.

#### InternViT (2023)

The 6B-parameter ViT from the original InternVL, for 224 × 224 images.

[![Paper]](https://arxiv.org/abs/2312.14238) [![Code]](https://github.com/OpenGVLab/InternVL) [![Weights]](https://huggingface.co/OpenGVLab/InternViT-6B-224px)

#### OryxViT (2024)

Encodes images and video at their native resolution.

[![Paper]](https://arxiv.org/abs/2409.12961) [![Code]](https://github.com/Oryx-mllm/Oryx) [![Weights]](https://huggingface.co/THUdyh/Oryx-ViT)

#### InternViT 2.5 (2024)

The 448-pixel InternViT, trained further with next-token prediction before multimodal fine-tuning.

[![Paper]](https://arxiv.org/abs/2412.05271) [![Code]](https://github.com/OpenGVLab/InternVL) [![Weights]](https://huggingface.co/OpenGVLab/InternViT-6B-448px-V2_5)

#### Qwen2.5-VL ViT (2025)

A native-resolution ViT trained from scratch, with window attention to reduce compute.

[![Paper]](https://arxiv.org/abs/2502.13923) [![Code]](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py)

#### MoonViT (2025)

A native-resolution encoder used in Kimi-VL, initialized from SigLIP.

[![Paper]](https://arxiv.org/abs/2504.07491) [![Code on Hugging Face]](https://huggingface.co/moonshotai/MoonViT-SO-400M/blob/main/modeling_moonvit.py) [![Weights]](https://huggingface.co/moonshotai/MoonViT-SO-400M)

#### DeepEncoder (2025)

SAM and CLIP in series with a token compressor between them, from DeepSeek-OCR.

[![Paper]](https://arxiv.org/abs/2510.18234) [![Code]](https://github.com/deepseek-ai/DeepSeek-OCR) [![Weights]](https://huggingface.co/deepseek-ai/DeepSeek-OCR)

#### DeepEncoder V2 (2026)

Swaps DeepEncoder's CLIP stage for a small language model that reorders visual tokens by content. From DeepSeek-OCR 2.

[![Paper]](https://arxiv.org/abs/2601.20552) [![Code]](https://github.com/deepseek-ai/DeepSeek-OCR-2) [![Weights]](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2)

#### Penguin-Encoder (2026)

A vision encoder initialized from a text-only language model instead of CLIP.

[![Paper]](https://arxiv.org/abs/2603.06569) [![Code]](https://github.com/tencent-ailab/Penguin-VL) [![Weights]](https://huggingface.co/tencent/Penguin-Encoder)

#### LLaVA-UHD v4 (2026)

Finds that encoding image slices beats global encoding, and compresses tokens inside the ViT.

[![Paper]](https://arxiv.org/abs/2605.08985) [![Code]](https://github.com/THUMAI-Lab/LLaVA-UHD-v4) [![Weights]](https://huggingface.co/PhoenixGS/LLaVA-UHD-v4-8M)

#### Stateful Visual Encoder (2026)

Conditions each image's features on earlier images to catch small changes between them.

[![Paper]](https://arxiv.org/abs/2606.04433) [![Code]](https://github.com/StatefulVisualEncoders/StatefulVisualEncoders)

## Domain-Specific Encoders

### Robotics

#### MVP (2022)

Masked pretraining on natural images, with the frozen encoder used for motor control.

[![Paper]](https://arxiv.org/abs/2203.06173) [![Code]](https://github.com/ir413/mvp)

#### R3M (2022)

Pretrained on Ego4D human video for robot manipulation.

[![Paper]](https://arxiv.org/abs/2203.12601) [![Archived code]](https://github.com/facebookresearch/r3m)

#### VIP (2022)

Learns a representation from human video that doubles as a reward function.

[![Paper]](https://arxiv.org/abs/2210.00030) [![Archived code]](https://github.com/facebookresearch/vip)

#### Voltron (2023)

Learns robot representations from human videos and their captions.

[![Paper]](https://arxiv.org/abs/2302.12766) [![Code]](https://github.com/siddk/voltron-robotics)

#### VC-1 (2023)

Compares pretrained encoders on 17 robot tasks and finds no single winner. The released model is trained on egocentric video and ImageNet.

[![Paper]](https://arxiv.org/abs/2303.18240) [![Code]](https://github.com/facebookresearch/eai-vc) [![Weights]](https://huggingface.co/facebook/vc1-large)

#### SPA (2024)

Gives a plain ViT 3D awareness through neural rendering.

[![Paper]](https://arxiv.org/abs/2410.08208) [![Code]](https://github.com/HaoyiZhu/SPA) [![Weights]](https://huggingface.co/HaoyiZhu/SPA)

#### DeFM (2026)

DINO-style self-distillation on 60M depth images, for robots with depth sensors.

[![Paper]](https://arxiv.org/abs/2601.18923) [![Code]](https://github.com/leggedrobotics/defm) [![Weights]](https://huggingface.co/leggedrobotics/defm)

### Medicine

#### BiomedCLIP (2023)

CLIP trained on 15M figure-caption pairs from biomedical articles.

[![Paper]](https://arxiv.org/abs/2303.00915) [![Weights]](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224)

#### MedSAM (2023)

SAM fine-tuned on 1.57M image-mask pairs from 10 medical imaging modalities.

[![Paper]](https://arxiv.org/abs/2304.12306) [![Code]](https://github.com/bowang-lab/MedSAM) [![Weights]](https://huggingface.co/wanglab/medsam-vit-base)

#### CONCH (2023)

An image-text model for pathology, trained on over 1.17M image-caption pairs.

[![Paper]](https://arxiv.org/abs/2307.12914) [![Code]](https://github.com/mahmoodlab/CONCH) [![Gated weights]](https://huggingface.co/MahmoodLab/CONCH)

#### PLIP (2023)

CLIP fine-tuned on 208,414 pathology images with descriptions that clinicians shared on Twitter and other public forums.

[![Paper on PubMed]](https://pubmed.ncbi.nlm.nih.gov/37592105/) [![Code]](https://github.com/PathologyFoundation/plip) [![Weights]](https://huggingface.co/vinid/plip)

#### UNI (2023)

A self-supervised pathology encoder trained on over 100M tissue patches from more than 100,000 slides.

[![Paper]](https://arxiv.org/abs/2308.15474) [![Code]](https://github.com/mahmoodlab/UNI) [![Gated weights]](https://huggingface.co/MahmoodLab/UNI)

#### RETFound (2023)

Self-supervised pretraining on 1.6M retinal images. Adapts to eye disease detection and to predicting systemic conditions such as heart failure.

[![Paper on PubMed]](https://pubmed.ncbi.nlm.nih.gov/37704728/) [![Code]](https://github.com/rmaphoh/RETFound) [![Gated weights]](https://huggingface.co/YukunZhou/RETFound_mae_natureCFP)

#### RAD-DINO (2024)

A chest X-ray encoder trained on images alone, without radiology reports.

[![Paper]](https://arxiv.org/abs/2401.10815) [![Weights]](https://huggingface.co/microsoft/rad-dino)

#### CT-CLIP (2024)

Aligns 3D chest CT scans with their radiology reports.

[![Paper]](https://arxiv.org/abs/2403.17834) [![Code]](https://github.com/ibrahimethemhamamci/CT-CLIP) [![Gated weights]](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE/tree/main/models/CT-CLIP-Related)

#### Prov-GigaPath (2024)

A pathology model with both tile-level and slide-level encoders.

[![Paper on PubMed]](https://pubmed.ncbi.nlm.nih.gov/38778098/) [![Code]](https://github.com/prov-gigapath/prov-gigapath) [![Gated weights]](https://huggingface.co/prov-gigapath/prov-gigapath)

#### Merlin (2024)

A 3D model for abdominal CT, trained with radiology reports and diagnosis codes.

[![Paper]](https://arxiv.org/abs/2406.06512) [![Code]](https://github.com/StanfordMIMI/Merlin) [![Weights]](https://huggingface.co/stanfordmimi/Merlin)

#### Virchow2 (2024)

Pathology encoders trained on 3.1M whole-slide images.

[![Paper]](https://arxiv.org/abs/2408.00738) [![Gated weights]](https://huggingface.co/paige-ai/Virchow2)

#### MedSigLIP (2025)

A medical image-text encoder, released with MedGemma.

[![Paper]](https://arxiv.org/abs/2507.05201) [![Code]](https://github.com/Google-Health/medgemma) [![Gated weights]](https://huggingface.co/google/medsiglip-448)

### Earth Observation

Encoders for satellite, radar and other Earth observation data. Google also publishes [precomputed AlphaEarth embeddings](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL) for each year at 10 m resolution.

#### SatMAE (2022)

Masked autoencoding for temporal and multispectral satellite images.

[![Paper]](https://arxiv.org/abs/2207.08051) [![Code]](https://github.com/sustainlab-group/SatMAE) [![Weights on GitHub]](https://github.com/sustainlab-group/SatMAE#model-weights)

#### Scale-MAE (2022)

Scales the positional encoding by the ground area an image covers, not by its resolution.

[![Paper]](https://arxiv.org/abs/2212.14532) [![Code]](https://github.com/bair-climate-initiative/scale-mae) [![Weights on GitHub]](https://github.com/bair-climate-initiative/scale-mae#pretrained-models)

#### RemoteCLIP (2023)

CLIP for satellite and drone images, trained on box and mask annotations converted into captions.

[![Paper]](https://arxiv.org/abs/2306.11029) [![Code]](https://github.com/ChenDelong1999/RemoteCLIP) [![Weights]](https://huggingface.co/chendelong/RemoteCLIP)

#### CROMA (2023)

Combines contrastive and masked learning on aligned radar and optical images.

[![Paper]](https://arxiv.org/abs/2311.00566) [![Code]](https://github.com/antofuller/CROMA) [![Weights]](https://huggingface.co/antofuller/CROMA)

#### DOFA (2024)

One model for many sensors, conditioned on the wavelength of each band.

[![Paper]](https://arxiv.org/abs/2403.15356) [![Code]](https://github.com/zhu-xlab/DOFA) [![Weights]](https://huggingface.co/earthflow/DOFA)

#### Prithvi-EO-2.0 (2024)

Trained on 4.2M global time series from NASA's Landsat and Sentinel-2 archive.

[![Paper]](https://arxiv.org/abs/2412.02732) [![Weights]](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-600M)

#### AnySat (2024)

One model for many resolutions, scales and sensors.

[![Paper]](https://arxiv.org/abs/2412.14123) [![Code]](https://github.com/gastruc/AnySat) [![Weights]](https://huggingface.co/g-astruc/AnySat)

#### Galileo (2025)

One model for optical, radar, elevation and weather data, with global and local features.

[![Paper]](https://arxiv.org/abs/2502.09356) [![Code]](https://github.com/nasaharvest/galileo) [![Weights]](https://huggingface.co/nasaharvest/galileo)

#### TerraMind (2025)

A generative model for Earth observation. It can generate missing modalities and use them as extra input.

[![Paper]](https://arxiv.org/abs/2504.11171) [![Code]](https://github.com/IBM/terramind) [![Weights]](https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-large)

#### AlphaEarth Foundations (2025)

Combines many data sources into global, annual embeddings for mapping with few labels.

[![Paper]](https://arxiv.org/abs/2507.22291)

#### OlmoEarth (2025)

An open multimodal model for Earth observation data over space and time, trained with masked modeling in latent space.

[![Paper]](https://arxiv.org/abs/2511.13655) [![Code]](https://github.com/allenai/olmoearth_pretrain) [![Weights]](https://huggingface.co/allenai/OlmoEarth-v1-Base)

### Biology

#### MegaDescriptor (2023)

Re-identifies individual animals across many species. Released with the WildlifeDatasets toolkit.

[![Paper]](https://arxiv.org/abs/2311.09118) [![Code]](https://github.com/WildlifeDatasets/wildlife-datasets) [![Weights]](https://huggingface.co/BVRA/MegaDescriptor-L-384)

#### BioCLIP (2023)

A CLIP model for the tree of life, trained with taxonomic labels.

[![Paper]](https://arxiv.org/abs/2311.18803) [![Code]](https://github.com/Imageomics/bioclip) [![Weights]](https://huggingface.co/imageomics/bioclip)

#### CA-MAE (2024)

Masked autoencoding for cell microscopy that accepts any number and order of channels. The linked weights are OpenPhenom, the public ViT-S/16.

[![Paper]](https://arxiv.org/abs/2404.10242) [![Code]](https://github.com/recursionpharma/maes_microscopy) [![Weights]](https://huggingface.co/recursionpharma/OpenPhenom)

#### BioCLIP 2 (2025)

Scales BioCLIP to 214M images. Its features also capture traits it was not trained on, such as habitat and beak size.

[![Paper]](https://arxiv.org/abs/2505.23883) [![Code]](https://github.com/Imageomics/bioclip-2) [![Weights]](https://huggingface.co/imageomics/bioclip-2)

### Documents

#### Donut (2021)

Reads document images directly with a Swin encoder and a text decoder, without OCR.

[![Paper]](https://arxiv.org/abs/2111.15664) [![Code]](https://github.com/clovaai/donut) [![Weights]](https://huggingface.co/naver-clova-ix/donut-base)

#### DiT (2022)

Document Image Transformer. Applies BEiT-style masked prediction to 42M unlabeled page images.

[![Paper]](https://arxiv.org/abs/2203.02378) [![Code]](https://github.com/microsoft/unilm/tree/master/dit) [![Weights]](https://huggingface.co/microsoft/dit-base)

#### LayoutLMv3 (2022)

Masks both words and image patches and learns to align them.

[![Paper]](https://arxiv.org/abs/2204.08387) [![Code]](https://github.com/microsoft/unilm/tree/master/layoutlmv3) [![Weights]](https://huggingface.co/microsoft/layoutlmv3-base)

#### ColPali (2024)

Retrieves document pages as images by matching query tokens to patch embeddings.

[![Paper]](https://arxiv.org/abs/2407.01449) [![Code]](https://github.com/illuin-tech/colpali) [![Adapter]](https://huggingface.co/vidore/colpali-v1.3) [![Base model]](https://huggingface.co/vidore/colpaligemma-3b-pt-448-base)

#### MonkeyOCRv2 (2026)

Compact encoders pretrained from scratch on 113M document samples.

[![Paper]](https://arxiv.org/abs/2607.11562) [![Code]](https://github.com/Yuliang-Liu/MonkeyOCRv2) [![Weights]](https://huggingface.co/zenosai/MonkeyOCRv2-B)

## Benchmarks and Analysis

Papers that evaluate, compare or analyze vision encoders.

#### Revisited Oxford and Paris (2018)

Landmark retrieval benchmark with corrected labels, three difficulty levels and 1M distractor images.

[![Paper]](https://arxiv.org/abs/1803.11285) [![Code]](https://github.com/filipradenovic/revisitop)

#### VTAB (2019)

Measures how well representations transfer to 19 varied tasks with few examples.

[![Paper]](https://arxiv.org/abs/1910.04867) [![Code]](https://github.com/google-research/task_adaptation)

#### Winoground (2022)

Tests whether a model can match two images to two captions that use the same words in a different order.

[![Paper]](https://arxiv.org/abs/2204.03162)

#### ARO (2022)

Tests attributes, relations and word order, and finds that image-text models often treat captions as bags of words.

[![Paper]](https://arxiv.org/abs/2210.01936) [![Code]](https://github.com/mertyg/vision-language-models-are-bows)

#### DataComp (2023)

A benchmark for CLIP training data. The training code is fixed and the resulting models are tested on 38 downstream test sets.

[![Paper]](https://arxiv.org/abs/2304.14108) [![Code]](https://github.com/mlfoundations/datacomp)

#### Battle of the Backbones (2023)

A large comparison of pretrained backbones on classification, detection and other tasks.

[![Paper]](https://arxiv.org/abs/2310.19909) [![Code]](https://github.com/hsouri/Battle-of-the-Backbones)

#### Eyes Wide Shut (2024)

Finds image pairs that CLIP confuses despite clear visual differences and turns them into the MMVP benchmark.

[![Paper]](https://arxiv.org/abs/2401.06209) [![Code]](https://github.com/tsb0601/MMVP)

#### Prismatic VLMs (2024)

Compares vision encoders and other design choices for vision-language models.

[![Paper]](https://arxiv.org/abs/2402.07865) [![Code]](https://github.com/TRI-ML/prismatic-vlms)

#### Probe3D (2024)

Probes how well visual foundation models capture 3D structure.

[![Paper]](https://arxiv.org/abs/2404.08636) [![Code]](https://github.com/mbanani/probe3d)

#### The Platonic Representation Hypothesis (2024)

Argues that vision and language models converge to similar representations as they grow.

[![Paper]](https://arxiv.org/abs/2405.07987) [![Code]](https://github.com/minyoungg/platonic-rep)

#### Cambrian-1 (2024)

Compares more than 20 vision encoders inside multimodal language models.

[![Paper]](https://arxiv.org/abs/2406.16860) [![Code]](https://github.com/cambrian-mllm/cambrian)

#### Eagle (2024)

Finds that simply concatenating tokens from several vision encoders works as well as more complex mixing.

[![Paper]](https://arxiv.org/abs/2408.15998) [![Code]](https://github.com/NVlabs/Eagle)

#### MIEB (2025)

Benchmarks 50 image and image-text embedding models on 130 tasks in 38 languages.

[![Paper]](https://arxiv.org/abs/2504.10471) [![Code]](https://github.com/embeddings-benchmark/mteb)

#### RAE (2025)

Replaces the VAE in diffusion transformers with frozen encoders such as DINO and SigLIP.

[![Paper]](https://arxiv.org/abs/2510.11690) [![Code]](https://github.com/bytetriper/RAE) [![Weights]](https://huggingface.co/nyu-visionx/RAE-collections)

#### MMEB-V3 (2026)

Benchmarks embeddings across text, images, video, audio and agent tasks.

[![Paper]](https://arxiv.org/abs/2604.23321) [![Code]](https://github.com/TIGER-AI-Lab/VLM2Vec)

#### Scaling Laws for Encoder-Free Pretraining (2026)

Compares scaling laws for multimodal models with and without a pretrained vision encoder.

[![Paper]](https://arxiv.org/abs/2609.35457)

#### RAVEL (2026)

Predicts how well an encoder will work in a multimodal model without training one.

[![Paper]](https://arxiv.org/abs/2610.05413) [![Code]](https://github.com/JuntaoTang/MLLM-VisionEncoder-Eval)

#### Unbundling Multimodal Vision Encoding (2026)

Separates the effects of pretraining, extra capacity and placement of the vision encoder.

[![Paper]](https://arxiv.org/abs/2611.17334)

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
