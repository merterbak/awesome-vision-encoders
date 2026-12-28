# Awesome Vision Encoders [![Awesome](https://awesome.re/badge.svg)](https://awesome.re)

A curated list of vision encoders, from CLIP and SigLIP to DINOv3 and V-JEPA 2 with papers, code and weights. These models turn images and video into vectors for search, segmentation, robotics and vision language models.

[251 papers in CSV](catalog.csv) · [Contribute](#contributing)

<picture>
  <source media="(max-width: 680px)" srcset="assets/encoder-mobile.png">
  <img src="assets/encoder.png" alt="DINOv2-S/14 encodes a cat photo into one 384-value image vector for search and 1,176 patch vectors for matching regions. Both eyes light up on the patch similarity map.">
</picture>

**How DINOv2 sees this photo.** The bars show the first 32 values of the image vector. The map compares each patch with the marked eye. Both eyes light up because their vectors are similar. [Photo credit](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea)

## Contents

- [Timeline](#timeline)
- [Pretraining](#pretraining) · [Language supervision](#language-supervised-encoders) · [Self-supervision](#self-supervised-encoders) · [Multi-teacher](#multi-teacher-encoders)
- [Backbone Architectures](#backbone-architectures) · [Efficient and on-device](#efficient-and-on-device)
- [Spatial and Video Encoders](#spatial-and-video-encoders) · [Video](#video-encoders) · [Feature upsampling](#feature-upsampling)
- [Retrieval and Matching](#retrieval-and-matching) · [Local features](#local-features) · [Multimodal retrieval](#multimodal-retrieval)
- [Encoders Built for Vision-Language Models](#encoders-built-for-vision-language-models)
- [Domain-Specific Encoders](#domain-specific-encoders) · [Robotics](#robotics) · [Medicine](#medicine) · [Earth observation](#earth-observation) · [Biology](#biology) · [Documents](#documents)
- [Benchmarks and Analysis](#benchmarks-and-analysis)
- [Libraries](#libraries)

## Timeline

![Selected encoders from 2019 to 2026 grouped by language supervision, self-supervision, distillation, geometry, video and retrieval.](assets/timeline.svg)

Papers appear in chronological order within each section. **Archived code** is read-only. **Gated weights** require accepting terms or requesting access.

## Pretraining

### Language-Supervised Encoders

These models learn from images paired with text. Contrastive ones let you search images with words. Some captioning models can't, because they come without a text encoder.

- [ALIGN](https://arxiv.org/abs/2102.05918) (2021) - Shows that scale can make up for noisy alt-text, using over 1B barely filtered pairs.
- [CLIP](https://arxiv.org/abs/2103.00020) (2021) - Learns a shared space for images and text from 400M pairs, enabling classification with text prompts. · [Code](https://github.com/openai/CLIP) · [Weights](https://huggingface.co/openai/clip-vit-large-patch14)
- [DeCLIP](https://arxiv.org/abs/2110.05208) (2021) - Adds self-supervision and nearest-neighbour supervision so CLIP needs less data. · [Code](https://github.com/Sense-GVT/DeCLIP)
- [FILIP](https://arxiv.org/abs/2111.07783) (2021) - Matches individual image patches to individual words instead of comparing one global vector.
- [LiT](https://arxiv.org/abs/2111.07991) (2021) - Freezes a pretrained image encoder and trains only the text side to match it. · [Code](https://github.com/google-research/big_vision)
- [BASIC](https://arxiv.org/abs/2111.10050) (2021) - Scales data, model and batch size together for contrastive learning.
- [SLIP](https://arxiv.org/abs/2112.12750) (2021) - Combines CLIP with a self-supervised image objective. · [Archived code](https://github.com/facebookresearch/SLIP) · [Weights](https://github.com/facebookresearch/SLIP#results-and-pre-trained-models)
- [BLIP](https://arxiv.org/abs/2201.12086) (2022) - Bootstraps captions with a generator and a filter, then trains for both image–text retrieval and captioning. · [Archived code](https://github.com/salesforce/BLIP) · [Weights](https://huggingface.co/Salesforce/blip-itm-base-coco)
- [CoCa](https://arxiv.org/abs/2205.01917) (2022) - Trains an image encoder with both contrastive and captioning losses in a shared architecture.
- [FLIP](https://arxiv.org/abs/2212.00794) (2022) - Drops a large share of image patches during training, which makes CLIP training much faster. · [Archived code](https://github.com/facebookresearch/flip) · [Weights](https://github.com/facebookresearch/flip#results-and-pre-trained-flip-models)
- [OpenCLIP](https://arxiv.org/abs/2212.07143) (2022) - Studies how CLIP scales on LAION data. · [Code](https://github.com/mlfoundations/open_clip) · [Weights](https://huggingface.co/laion/CLIP-ViT-bigG-14-laion2B-39B-b160k)
- [SigLIP](https://arxiv.org/abs/2303.15343) (2023) - Replaces the softmax contrastive loss with a pairwise sigmoid loss that works well at smaller batch sizes. · [Code](https://github.com/google-research/big_vision) · [Weights](https://huggingface.co/google/siglip-so400m-patch14-384)
- [EVA-CLIP](https://arxiv.org/abs/2303.15389) (2023) - Better initialization, optimization and augmentation for training large CLIP models. · [Code](https://github.com/baaivision/EVA)
- [ImageBind](https://arxiv.org/abs/2305.05665) (2023) - Uses images to align text, audio, depth, thermal data and motion sensor readings in a shared embedding space. · [Code](https://github.com/facebookresearch/ImageBind) · [Weights](https://github.com/facebookresearch/ImageBind#imagebind-model)
- [CLIPA](https://arxiv.org/abs/2305.07017) (2023) - Finds that larger encoders can be trained on shorter image and text sequences, cutting training cost. · [Code](https://github.com/UCSC-VLAA/CLIPA)
- [CapPa](https://arxiv.org/abs/2306.07915) (2023) - Shows that plain image captioning is a strong way to pretrain a vision encoder. · [Code](https://github.com/google-research/big_vision)
- [CLIPA-v2](https://arxiv.org/abs/2306.15658) (2023) - Extends short-sequence training to fine-tuning and scales the recipe to ViT-H/14. · [Code](https://github.com/UCSC-VLAA/CLIPA) · [Weights](https://huggingface.co/UCSC-VLAA/ViT-H-14-CLIPA-336-datacomp1B)
- [MetaCLIP](https://arxiv.org/abs/2309.16671) (2023) - Reconstructs how CLIP's data was selected and makes the curation transparent. · [Code](https://github.com/facebookresearch/MetaCLIP) · [Weights](https://huggingface.co/facebook/metaclip-h14-fullcc2.5b)
- [DFN](https://arxiv.org/abs/2309.17425) (2023) - Trains a network whose only job is to filter the training data for better CLIP models. · [Weights](https://huggingface.co/apple/DFN5B-CLIP-ViT-H-14-378)
- [SILC](https://arxiv.org/abs/2310.13355) (2023) - Adds local-to-global self-distillation to CLIP for better dense features.
- [EVA-CLIP-18B](https://arxiv.org/abs/2402.04252) (2024) - Scales an open CLIP model to 18B parameters. · [Code](https://github.com/baaivision/EVA) · [Weights](https://huggingface.co/BAAI/EVA-CLIP-18B)
- [Long-CLIP](https://arxiv.org/abs/2403.15378) (2024) - Extends CLIP beyond its 77-token text limit so it can handle long captions. · [Code](https://github.com/beichenzbc/Long-CLIP) · [Weights](https://huggingface.co/BeichenZhang/LongCLIP-L)
- [LocCa](https://arxiv.org/abs/2403.19596) (2024) - Adds location-aware captioning, so the encoder learns where things are as well as what they are.
- [ViTamin](https://arxiv.org/abs/2404.02132) (2024) - A hybrid convolution-transformer backbone designed for vision-language training. · [Code](https://github.com/Beckschen/ViTamin) · [Weights](https://huggingface.co/jienengchen/ViTamin-XL-384px)
- [CLOC](https://arxiv.org/abs/2410.02746) (2024) - Adds region-text contrastive learning to improve localization.
- [TIPS](https://arxiv.org/abs/2410.16512) (2024) - Combines image-text learning with self-supervised losses for spatially aware features. · [Code](https://github.com/google-deepmind/tips) · [Weights](https://huggingface.co/google/tipsv1-g14)
- [SuperClass](https://arxiv.org/abs/2411.03313) (2024) - Uses raw text tokens as classification labels, with no text encoder at all. · [Code](https://github.com/x-cls/superclass)
- [LLM2CLIP](https://arxiv.org/abs/2411.04997) (2024) - Aligns image features with a language model trained to distinguish captions. · [Code](https://github.com/microsoft/LLM2CLIP) · [Weights](https://huggingface.co/microsoft/LLM2CLIP-Openai-L-14-336)
- [AIMv2](https://arxiv.org/abs/2411.14402) (2024) - Pretrains the encoder with a decoder that generates both image patches and text tokens. · [Code](https://github.com/apple-aiml-research/ml-aim) · [Weights](https://huggingface.co/apple/aimv2-large-patch14-224)
- [CLIPS](https://arxiv.org/abs/2411.16828) (2024) - Learns from synthetic captions and finds that short pieces of them work best. · [Code](https://github.com/UCSC-VLAA/CLIPS) · [Weights](https://huggingface.co/UCSC-VLAA/ViT-H-14-CLIPS-224-Recap-DataComp-1B)
- [dino.txt](https://arxiv.org/abs/2412.16334) (2024) - Aligns a text encoder with frozen DINOv2 features, for both whole images and single patches. · [Code](https://github.com/facebookresearch/dinov2) · [Weights](https://github.com/facebookresearch/dinov2#pretrained-heads---zero-shot-tasks-with-dinotxt)
- [SigLIP 2](https://arxiv.org/abs/2502.14786) (2025) - Adds captioning, self-distillation, masked prediction and multilingual data to SigLIP. Includes NaFlex variants for flexible aspect ratios. · [Code](https://github.com/google-research/big_vision) · [Weights](https://huggingface.co/google/siglip2-so400m-patch14-384)
- [TULIP](https://arxiv.org/abs/2503.15485) (2025) - A CLIP replacement that adds image-image, text-text and reconstruction objectives for finer visual detail. · [Code](https://github.com/tulip-berkeley/open_clip) · [Weights](https://github.com/tulip-berkeley/open_clip#model-checkpoints)
- [Perception Encoder](https://arxiv.org/abs/2504.13181) (2025) - Finds that a contrastive model's best features sit in its middle layers, and adds versions tuned for language models and dense prediction. · [Code](https://github.com/facebookresearch/perception_models) · [Weights](https://huggingface.co/facebook/PE-Core-L14-336)
- [OpenVision](https://arxiv.org/abs/2505.04601) (2025) - A family of encoders in many sizes with open data, code and weights. · [Code](https://github.com/UCSC-VLAA/OpenVision) · [Weights](https://huggingface.co/UCSC-VLAA/openvision-vit-large-patch14-224)
- [FG-CLIP](https://arxiv.org/abs/2505.05071) (2025) - Trains on long captions, region annotations and hard negatives for fine-grained alignment. · [Code](https://github.com/360CVGroup/FG-CLIP) · [Weights](https://huggingface.co/qihoo360/fg-clip-large)
- [MetaCLIP 2](https://arxiv.org/abs/2507.22062) (2025) - Trains CLIP from scratch on web data in many languages without losing accuracy in English. · [Code](https://github.com/facebookresearch/MetaCLIP) · [Weights](https://huggingface.co/facebook/metaclip-2-worldwide-giant)
- [OpenVision 2](https://arxiv.org/abs/2509.01644) (2025) - Removes the text encoder and contrastive loss, leaving only captioning. · [Code](https://github.com/UCSC-VLAA/OpenVision) · [Weights](https://huggingface.co/UCSC-VLAA/openvision2-vit-large-patch14-224-vision-only)
- [FG-CLIP 2](https://arxiv.org/abs/2510.10921) (2025) - A bilingual English and Chinese model for fine-grained alignment. · [Code](https://github.com/360CVGroup/FG-CLIP) · [Weights](https://huggingface.co/qihoo360/fg-clip2-base)
- [OpenVision 3](https://arxiv.org/abs/2601.15369) (2026) - Trains a ViT on compressed image latents with reconstruction, captioning and contrastive losses for both generation and understanding. · [Code](https://github.com/UCSC-VLAA/OpenVision) · [Weights](https://huggingface.co/UCSC-VLAA/openvision3-vit-large-patch2-32)
- [TIPSv2](https://arxiv.org/abs/2604.12012) (2026) - Distills patch-level features so that text can localize regions within an image. · [Code](https://github.com/google-deepmind/tips) · [Weights](https://huggingface.co/google/tipsv2-b14)
- [GenLIP](https://arxiv.org/abs/2605.00809) (2026) - Trains a ViT to predict caption tokens directly, with no contrastive loss and no separate text decoder. · [Code](https://github.com/YanFangCS/GenLIP) · [Weights](https://huggingface.co/YanFang/GenLIP-So16-224)
- [LeVLJEPA](https://arxiv.org/abs/2607.00784) (2026) - Replaces contrastive learning with cross-modal prediction, so no negative pairs are needed. · [Code](https://github.com/MLO-lab/LeVLJEPA) · [Weights](https://huggingface.co/lukaskuhn/LeVLJEPA-ViT-B-DataComp-200k)
- [Clipstral](https://arxiv.org/abs/2611.40240) (2026) - Embeds images, video and text in many languages in one space, and processes each image at its native resolution. Released as Mistral Multimodal Embed 1B. · [Code](https://github.com/mistral/mistral-multimodal-embed) · [Weights](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B)
- [SdLIP](https://arxiv.org/abs/2612.02243) (2026) - Uses one set of tokens for what is in the image and another for where it is, so learning from captions does not cost spatial detail. · [Code](https://github.com/hku-sail/SdLIP) · [Weights](https://huggingface.co/almoonysl/SdLIP-300M-256px-pretrain)

### Self-Supervised Encoders

These models learn from images without captions or labels. Their patch features are useful for segmentation, depth estimation and matching.

#### Contrastive and Self-Distillation

- [MoCo](https://arxiv.org/abs/1911.05722) (2019) - Contrastive learning with a momentum encoder and a queue of negatives. · [Archived code](https://github.com/facebookresearch/moco)
- [SimCLR](https://arxiv.org/abs/2002.05709) (2020) - A simple contrastive framework that showed how much augmentation and a projection head matter. · [Archived code](https://github.com/google-research/simclr)
- [BYOL](https://arxiv.org/abs/2006.07733) (2020) - Learns without negative pairs by predicting the output of a slowly updated copy of itself. · [Code](https://github.com/google-deepmind/deepmind-research/tree/master/byol) · [Weights](https://github.com/google-deepmind/deepmind-research/tree/master/byol#pretraining)
- [SwAV](https://arxiv.org/abs/2006.09882) (2020) - Compares cluster assignments across views, and introduces multi-crop. · [Archived code](https://github.com/facebookresearch/swav) · [Weights](https://github.com/facebookresearch/swav#model-zoo)
- [SimSiam](https://arxiv.org/abs/2011.10566) (2020) - Learns without negative pairs, large batches or a momentum encoder, and shows that stopping the gradient on one branch is key to avoiding collapse. · [Archived code](https://github.com/facebookresearch/simsiam)
- [Barlow Twins](https://arxiv.org/abs/2103.03230) (2021) - Avoids collapse by reducing redundancy between embedding dimensions. · [Archived code](https://github.com/facebookresearch/barlowtwins) · [Weights](https://github.com/facebookresearch/barlowtwins#pretrained-model)
- [MoCo v3](https://arxiv.org/abs/2104.02057) (2021) - Studies what makes self-supervised vision transformers unstable and how to fix it. · [Archived code](https://github.com/facebookresearch/moco-v3)
- [DINO](https://arxiv.org/abs/2104.14294) (2021) - Self-distillation with no labels. Its attention maps reveal object boundaries. · [Archived code](https://github.com/facebookresearch/dino) · [Weights](https://huggingface.co/facebook/dino-vitb16)
- [VICReg](https://arxiv.org/abs/2105.04906) (2021) - Prevents collapse with explicit variance, invariance and covariance terms. · [Archived code](https://github.com/facebookresearch/vicreg) · [Weights](https://github.com/facebookresearch/vicreg#pre-trained-models)
- [DINOv2](https://arxiv.org/abs/2304.07193) (2023) - General-purpose frozen features trained on a large curated image set. · [Code](https://github.com/facebookresearch/dinov2) · [Weights](https://huggingface.co/facebook/dinov2-giant)
- [Registers](https://arxiv.org/abs/2309.16588) (2023) - Adds extra tokens that remove artifacts from the feature maps of large vision transformers. · [Code](https://github.com/facebookresearch/dinov2) · [Weights](https://huggingface.co/facebook/dinov2-with-registers-giant)
- [Test-Time Registers](https://arxiv.org/abs/2506.08010) (2025) - Removes feature map artifacts from existing models without retraining them. · [Code](https://github.com/nickjiang2378/test-time-registers) · [Weights](https://huggingface.co/amildravid4292/clip-vitb16-test-time-registers)
- [Franca](https://arxiv.org/abs/2507.14137) (2025) - An open-data, open-code, open-weight model using nested Matryoshka clustering. · [Code](https://github.com/valeoai/Franca) · [Weights](https://github.com/valeoai/Franca#pretrained-models)
- [DINOv3](https://arxiv.org/abs/2508.10104) (2025) - Scales self-supervision to 7B parameters and uses Gram anchoring to preserve similarities between patch features during training. · [Code](https://github.com/facebookresearch/dinov3) · [Gated weights](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
- [JEM](https://arxiv.org/abs/2610.10013) (2026) - Aligns matching patches across views with one objective derived from information theory.

#### Masked and Predictive

- [BEiT](https://arxiv.org/abs/2106.08254) (2021) - Predicts discrete visual tokens for masked patches, in the style of BERT. · [Code](https://github.com/microsoft/unilm) · [Weights](https://huggingface.co/microsoft/beit-base-patch16-224-pt22k)
- [MAE](https://arxiv.org/abs/2111.06377) (2021) - Masks 75% of the image and reconstructs the pixels with a light decoder. · [Archived code](https://github.com/facebookresearch/mae) · [Weights](https://huggingface.co/facebook/vit-mae-base)
- [iBOT](https://arxiv.org/abs/2111.07832) (2021) - Combines masked image modeling with self-distillation and an online tokenizer. · [Archived code](https://github.com/bytedance/ibot) · [Weights](https://github.com/bytedance/ibot#pre-trained-models)
- [SimMIM](https://arxiv.org/abs/2111.09886) (2021) - Masked image modeling reduced to raw pixel regression with a simple head. · [Archived code](https://github.com/microsoft/SimMIM) · [Weights](https://huggingface.co/microsoft/swin-base-simmim-window6-192)
- [MaskFeat](https://arxiv.org/abs/2112.09133) (2021) - Predicts HOG features of masked regions instead of pixels. · [Code](https://github.com/facebookresearch/SlowFast)
- [data2vec](https://arxiv.org/abs/2202.03555) (2022) - One self-supervised objective for vision, speech and language. · [Archived code](https://github.com/facebookresearch/fairseq) · [Weights](https://huggingface.co/facebook/data2vec-vision-base)
- [MSN](https://arxiv.org/abs/2204.07141) (2022) - Matches masked views to unmasked ones, which helps when labels are scarce. · [Archived code](https://github.com/facebookresearch/msn) · [Weights](https://huggingface.co/facebook/vit-msn-large)
- [BEiT v2](https://arxiv.org/abs/2208.06366) (2022) - Learns a semantic visual tokenizer to give masked modeling better targets. · [Code](https://github.com/microsoft/unilm)
- [EVA](https://arxiv.org/abs/2211.07636) (2022) - Predicts CLIP features of masked patches, at the 1B-parameter scale. · [Code](https://github.com/baaivision/EVA)
- [I-JEPA](https://arxiv.org/abs/2301.08243) (2023) - Predicts the representations of missing image blocks rather than their pixels. · [Archived code](https://github.com/facebookresearch/ijepa) · [Weights](https://huggingface.co/facebook/ijepa_vith14_1k)
- [EVA-02](https://arxiv.org/abs/2303.11331) (2023) - An updated transformer design pretrained to reconstruct CLIP features. · [Code](https://github.com/baaivision/EVA)
- [AIM](https://arxiv.org/abs/2401.08541) (2024) - Pretrains on images by predicting patches one after another, like a language model. · [Code](https://github.com/apple-aiml-research/ml-aim) · [Weights](https://huggingface.co/apple/AIM-7B)
- [CAPI](https://arxiv.org/abs/2502.08769) (2025) - Predicts cluster assignments of masked patches in latent space. · [Code](https://github.com/facebookresearch/capi) · [Weights](https://github.com/facebookresearch/capi#pretrained-models)
- [Web-SSL](https://arxiv.org/abs/2504.01017) (2025) - Scales language-free training on web images and compares it with CLIP on visual question answering. · [Code](https://github.com/facebookresearch/webssl) · [Weights](https://huggingface.co/facebook/webssl-dino7b-full8b-518)
- [LeJEPA](https://arxiv.org/abs/2511.08544) (2025) - Gives JEPA training a theoretical basis and replaces common heuristics with one regularizer. · [Code](https://github.com/galilai-group/lejepa)
- [Pixio](https://arxiv.org/abs/2512.15715) (2025) - A modernized MAE, trained on 2B web images, aimed at dense prediction. · [Code](https://github.com/facebookresearch/pixio) · [Gated weights](https://huggingface.co/facebook/pixio-vith16)
- [NEPA](https://arxiv.org/abs/2512.16922) (2025) - Trains a causal transformer to predict the embedding of the next patch, without pixel reconstruction, discrete tokens or a contrastive loss. · [Code](https://github.com/SihanXU/nepa) · [Weights](https://huggingface.co/SixAILab/nepa-large-patch14-224)
- [LingBot-Vision](https://arxiv.org/abs/2607.05247) (2026) - Predicts masked boundaries to learn fine spatial detail for depth estimation and other dense tasks. · [Code](https://github.com/robbyant/lingbot-vision) · [Weights](https://huggingface.co/robbyant/lingbot-vision-vit-large)

### Multi-Teacher Encoders

Each model learns from several others, such as CLIP, DINOv2 and SAM, to combine their strengths.

- [SAM-CLIP](https://arxiv.org/abs/2310.15308) (2023) - Merges SAM and CLIP into a single backbone.
- [AM-RADIO](https://arxiv.org/abs/2312.06709) (2023) - Distills CLIP, DINOv2 and SAM into one model. · [Code](https://github.com/NVlabs/RADIO) · [Weights](https://huggingface.co/nvidia/RADIO)
- [Theia](https://arxiv.org/abs/2407.20179) (2024) - Distills several vision models into a compact encoder for robot learning. · [Code](https://github.com/rai-opensource/theia) · [Weights](https://huggingface.co/theaiinstitute/theia-base-patch16-224-cdiv)
- [UNIC](https://arxiv.org/abs/2408.05088) (2024) - Studies multi-teacher distillation for classification and balances the influence of each teacher. · [Code](https://github.com/naver/unic)
- [RADIOv2.5](https://arxiv.org/abs/2412.07679) (2024) - Keeps features consistent across image resolutions and balances how much the model learns from each teacher. · [Code](https://github.com/NVlabs/RADIO)
- [DUNE](https://arxiv.org/abs/2503.14405) (2025) - Distills one encoder from both 2D and 3D teachers. · [Code](https://github.com/naver/dune) · [Weights](https://github.com/naver/dune#pre-trained-models)
- [SigLino](https://arxiv.org/abs/2512.20157) (2025) - Distills SigLIP 2 and DINOv3 together into dense and mixture-of-experts students. · [Code](https://github.com/tiiuae/siglino) · [Weights](https://huggingface.co/tiiuae/siglino-0.6B)
- [C-RADIOv4](https://arxiv.org/abs/2601.17237) (2026) - Learns from SigLIP 2, DINOv3 and SAM 3, with better any-resolution support. · [Code](https://github.com/NVlabs/RADIO) · [Weights](https://huggingface.co/nvidia/C-RADIOv4-H)

## Backbone Architectures

Network designs used to build vision encoders.

- [ResNet](https://arxiv.org/abs/1512.03385) (2015) - Residual connections that made very deep networks trainable. · [Code](https://github.com/KaimingHe/deep-residual-networks)
- [DenseNet](https://arxiv.org/abs/1608.06993) (2016) - Concatenates features from earlier layers within each block so later layers can reuse them directly. · [Code](https://github.com/liuzhuang13/DenseNet)
- [BiT](https://arxiv.org/abs/1912.11370) (2019) - Pretrains ResNet variants with group normalization and standardized weights, then transfers them to tasks with few labels. · [Archived code](https://github.com/google-research/big_transfer) · [Weights](https://huggingface.co/google/bit-50)
- [ViT](https://arxiv.org/abs/2010.11929) (2020) - Splits an image into patches and processes them with a standard transformer. · [Code](https://github.com/google-research/vision_transformer) · [Weights](https://huggingface.co/google/vit-base-patch16-224)
- [DeiT](https://arxiv.org/abs/2012.12877) (2020) - Trains vision transformers on ImageNet alone, using distillation. · [Archived code](https://github.com/facebookresearch/deit) · [Weights](https://huggingface.co/facebook/deit-base-distilled-patch16-224)
- [PVT](https://arxiv.org/abs/2102.12122) (2021) - A pyramid-shaped transformer for detection and segmentation. · [Code](https://github.com/whai362/PVT)
- [Swin Transformer](https://arxiv.org/abs/2103.14030) (2021) - A hierarchical transformer with attention in shifted local windows. · [Archived code](https://github.com/microsoft/Swin-Transformer) · [Weights](https://huggingface.co/microsoft/swin-large-patch4-window7-224)
- [CoAtNet](https://arxiv.org/abs/2106.04803) (2021) - Stacks convolution and attention stages in one network.
- [AugReg](https://arxiv.org/abs/2106.10270) (2021) - Studies how data size, augmentation and regularization trade off when training ViTs. · [Code](https://github.com/google-research/vision_transformer)
- [Swin V2](https://arxiv.org/abs/2111.09883) (2021) - Scales Swin to larger models and higher resolutions. · [Archived code](https://github.com/microsoft/Swin-Transformer) · [Weights](https://huggingface.co/microsoft/swinv2-tiny-patch4-window16-256)
- [ConvNeXt](https://arxiv.org/abs/2201.03545) (2022) - A pure convolutional network updated with design choices from transformers. · [Archived code](https://github.com/facebookresearch/ConvNeXt) · [Weights](https://huggingface.co/facebook/convnext-base-224)
- [ViTDet](https://arxiv.org/abs/2203.16527) (2022) - Shows that a plain, non-hierarchical ViT works well for object detection. · [Code](https://github.com/facebookresearch/detectron2)
- [MaxViT](https://arxiv.org/abs/2204.01697) (2022) - Combines block attention and grid attention for local and global context. · [Archived code](https://github.com/google-research/maxvit)
- [DeiT III](https://arxiv.org/abs/2204.07118) (2022) - A simple supervised training recipe that makes plain ViTs competitive again. · [Archived code](https://github.com/facebookresearch/deit)
- [InternImage](https://arxiv.org/abs/2211.05778) (2022) - A large convolutional model built on deformable convolutions. · [Code](https://github.com/OpenGVLab/InternImage) · [Weights](https://huggingface.co/OpenGVLab/internimage_l_22k_384)
- [FlexiViT](https://arxiv.org/abs/2212.08013) (2022) - One set of weights that works across many patch sizes. · [Code](https://github.com/google-research/big_vision)
- [ConvNeXt V2](https://arxiv.org/abs/2301.00808) (2023) - Pairs ConvNeXt with masked autoencoder pretraining. · [Archived code](https://github.com/facebookresearch/ConvNeXt-V2) · [Weights](https://huggingface.co/facebook/convnextv2-base-22k-224)
- [ViT-22B](https://arxiv.org/abs/2302.05442) (2023) - Describes how to train a 22B-parameter vision transformer stably.
- [SoViT](https://arxiv.org/abs/2305.13035) (2023) - Uses scaling laws to choose model shape. The source of the So400m size used by SigLIP. · [Code](https://github.com/google-research/big_vision)
- [Hiera](https://arxiv.org/abs/2306.00989) (2023) - Strips a hierarchical transformer down to basics and relies on MAE pretraining. Used in SAM 2. · [Code](https://github.com/facebookresearch/hiera) · [Weights](https://huggingface.co/facebook/hiera-base-224-hf)
- [NaViT](https://arxiv.org/abs/2307.06304) (2023) - Packs images of any resolution and aspect ratio into one training sequence.
- [Vision Mamba](https://arxiv.org/abs/2401.09417) (2024) - A vision backbone built on bidirectional state space models. · [Code](https://github.com/hustvl/Vim) · [Weights](https://huggingface.co/hustvl/Vim-tiny)
- [VMamba](https://arxiv.org/abs/2401.10166) (2024) - A state space backbone that scans the image along four directions. · [Code](https://github.com/MzeroMiko/VMamba)
- [MambaVision](https://arxiv.org/abs/2407.08083) (2024) - A hybrid backbone that follows Mamba blocks with self-attention in the final layers to capture long-range context. · [Code](https://github.com/NVlabs/MambaVision) · [Weights](https://huggingface.co/nvidia/MambaVision-T-1K)
- [ViT-5](https://arxiv.org/abs/2602.08071) (2026) - Updates the plain ViT with five years of changes to normalization, position encoding and gating. · [Code](https://github.com/wangf3014/ViT-5) · [Weights](https://huggingface.co/FengWang3211/ViT-5)
- [CanViT](https://arxiv.org/abs/2603.22570) (2026) - Looks at a scene through a series of glimpses and keeps a memory of the whole. · [Code](https://github.com/m2b3/CanViT) · [Weights](https://huggingface.co/canvit/canvitb16-add-vpe-pretrain-g128px-s512px-in1k-dv3b16-2026-06-22)

### Efficient and On-Device

Small or fast encoders for phones, edge devices and real-time use.

- [MobileNetV2](https://arxiv.org/abs/1801.04381) (2018) - Uses inverted residual blocks and narrow linear bottlenecks to reduce memory use on mobile devices. · [Code](https://github.com/tensorflow/models/tree/master/research/slim/nets/mobilenet)
- [EfficientNet](https://arxiv.org/abs/1905.11946) (2019) - Scales network depth, width and input resolution together. · [Code](https://github.com/tensorflow/tpu/tree/master/models/official/efficientnet) · [Weights](https://huggingface.co/google/efficientnet-b0)
- [EfficientNetV2](https://arxiv.org/abs/2104.00298) (2021) - Uses architecture search to find convolutional networks that train faster, and raises image size and regularization together during training. · [Archived code](https://github.com/google/automl/tree/master/efficientnetv2) · [Weights](https://huggingface.co/timm/tf_efficientnetv2_s.in21k_ft_in1k)
- [MobileViT](https://arxiv.org/abs/2110.02178) (2021) - A lightweight hybrid of convolutions and transformers for mobile devices. · [Code](https://github.com/apple-aiml-research/ml-cvnets) · [Weights](https://huggingface.co/apple/mobilevit-small)
- [EfficientViT](https://arxiv.org/abs/2205.14756) (2022) - Uses multi-scale linear attention for fast high-resolution prediction. · [Code](https://github.com/mit-han-lab/efficientvit) · [Weights](https://huggingface.co/han-cai/efficientvit-cls)
- [EfficientFormer](https://arxiv.org/abs/2206.01191) (2022) - Redesigns vision transformers around latency measured on a phone. · [Code](https://github.com/snap-research/EfficientFormer) · [Weights](https://huggingface.co/snap-research/efficientformer-l1-300)
- [TinyViT](https://arxiv.org/abs/2207.10666) (2022) - Small transformers pretrained by distilling large models on large datasets. · [Archived code](https://github.com/microsoft/Cream)
- [ToMe](https://arxiv.org/abs/2210.09461) (2022) - Speeds up an existing ViT by gradually merging similar tokens, with no retraining required. · [Archived code](https://github.com/facebookresearch/ToMe)
- [FastViT](https://arxiv.org/abs/2303.14189) (2023) - A hybrid network that merges its training-time branches for faster inference. · [Code](https://github.com/apple-aiml-research/ml-fastvit) · [Weights](https://github.com/apple-aiml-research/ml-fastvit#fastvit-model-zoo)
- [RepViT](https://arxiv.org/abs/2307.09283) (2023) - A mobile convolutional network built with lessons from efficient transformers. · [Code](https://github.com/THU-MIG/RepViT) · [Weights](https://github.com/THU-MIG/RepViT#repvit-revisiting--mobile-cnn-from-vit-perspective)
- [TinyCLIP](https://arxiv.org/abs/2309.12314) (2023) - Shrinks CLIP by reusing part of its weights and copying how it matches images with text. · [Archived code](https://github.com/microsoft/Cream) · [Weights](https://huggingface.co/wkcn/TinyCLIP-ViT-39M-16-Text-19M-YFCC15M)
- [MobileCLIP](https://arxiv.org/abs/2311.17049) (2023) - Fast image-text models trained on a dataset that already includes captions and embeddings from larger models. · [Code](https://github.com/apple-aiml-research/ml-mobileclip) · [Weights](https://huggingface.co/apple/MobileCLIP-S2-OpenCLIP)
- [MobileNetV4](https://arxiv.org/abs/2404.10518) (2024) - Merges inverted bottleneck, ConvNeXt and feed-forward designs into one block, then searches for models that run fast across phone CPUs, GPUs and accelerators. · [Code](https://github.com/tensorflow/models/blob/master/official/vision/modeling/backbones/mobilenet.py)
- [FastVLM](https://arxiv.org/abs/2412.13303) (2024) - Introduces FastViTHD, a hybrid encoder that outputs fewer tokens at high resolution. · [Code](https://github.com/apple-aiml-research/ml-fastvlm) · [Weights](https://huggingface.co/apple/FastVLM-0.5B)
- [MobileCLIP2](https://arxiv.org/abs/2508.20691) (2025) - Improves MobileCLIP with better teachers and captions. · [Code](https://github.com/apple-aiml-research/ml-mobileclip) · [Weights](https://huggingface.co/apple/MobileCLIP2-S0)
- [EUPE](https://arxiv.org/abs/2603.22387) (2026) - Distills several expert encoders into a large proxy teacher, then into one small encoder. · [Code](https://github.com/facebookresearch/EUPE) · [Weights](https://huggingface.co/facebook/EUPE-ViT-B)

## Spatial and Video Encoders

### Segmentation, Geometry and Humans

These systems produce masks, depth or 3D geometry. Some checkpoints include a task decoder alongside the backbone.

- [CroCo v2](https://arxiv.org/abs/2211.10408) (2022) - Learns 3D structure by completing one view of a scene from another. · [Code](https://github.com/naver/croco) · [Weights](https://github.com/naver/croco#preparation)
- [SAM](https://arxiv.org/abs/2304.02643) (2023) - Promptable segmentation with a heavy image encoder that runs once per image. · [Code](https://github.com/facebookresearch/segment-anything) · [Weights](https://huggingface.co/facebook/sam-vit-huge)
- [DUSt3R](https://arxiv.org/abs/2312.14132) (2023) - Reconstructs a scene by predicting a 3D point for each pixel in a pair of views. · [Code](https://github.com/naver/dust3r) · [Weights](https://huggingface.co/naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt)
- [Depth Anything V2](https://arxiv.org/abs/2406.09414) (2024) - Trains a DINOv2-based depth estimator with synthetic labels and pseudo-labeled real images. · [Code](https://github.com/DepthAnything/Depth-Anything-V2) · [Weights](https://huggingface.co/depth-anything/Depth-Anything-V2-Small)
- [MASt3R](https://arxiv.org/abs/2406.09756) (2024) - Adds local descriptors to DUSt3R so that two views can be matched directly. · [Code](https://github.com/naver/mast3r) · [Weights](https://huggingface.co/naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric)
- [SAM 2](https://arxiv.org/abs/2408.00714) (2024) - Extends promptable segmentation to video with a Hiera encoder and streaming memory. · [Code](https://github.com/facebookresearch/sam2) · [Weights](https://huggingface.co/facebook/sam2-hiera-large)
- [Sapiens](https://arxiv.org/abs/2408.12569) (2024) - High-resolution transformers pretrained on images of people. · [Code](https://github.com/facebookresearch/sapiens) · [Weights](https://huggingface.co/facebook/sapiens-pretrain-1b)
- [VGGT](https://arxiv.org/abs/2503.11651) (2025) - Predicts camera parameters, depth, 3D points and tracks across views in one forward pass. · [Code](https://github.com/facebookresearch/vggt) · [Weights](https://huggingface.co/facebook/VGGT-1B)
- [Depth Anything 3](https://arxiv.org/abs/2511.10647) (2025) - Predicts depth and camera rays from any number of views with one plain transformer, whether or not camera poses are known. · [Code](https://github.com/ByteDance-Seed/Depth-Anything-3) · [Weights](https://huggingface.co/depth-anything/DA3-BASE)
- [SAM 3](https://arxiv.org/abs/2511.16719) (2025) - Finds and segments every instance of a concept given as text or an example. · [Code](https://github.com/facebookresearch/sam3) · [Gated weights](https://huggingface.co/facebook/sam3)
- [E-RayZer](https://arxiv.org/abs/2512.10950) (2025) - Learns 3D-aware features without labels by predicting cameras and 3D Gaussians from several views and rendering them back. · [Code](https://github.com/QitaoZhao/E-RayZer) · [Weights](https://huggingface.co/qitaoz/E-RayZer)
- [Sapiens2](https://arxiv.org/abs/2604.21681) (2026) - Adds a contrastive objective, 1B training images and models up to 5B parameters. · [Code](https://github.com/facebookresearch/sapiens2) · [Weights](https://huggingface.co/facebook/sapiens2-pretrain-1b)

### Video Encoders

Encoders that model time as well as space.

- [SlowFast](https://arxiv.org/abs/1812.03982) (2018) - Pairs a low-frame-rate pathway for appearance with a lightweight high-frame-rate pathway for motion. · [Code](https://github.com/facebookresearch/SlowFast)
- [TimeSformer](https://arxiv.org/abs/2102.05095) (2021) - Applies attention over time and space separately. · [Archived code](https://github.com/facebookresearch/TimeSformer) · [Weights](https://huggingface.co/facebook/timesformer-base-finetuned-k400)
- [ViViT](https://arxiv.org/abs/2103.15691) (2021) - Compares several ways to split a video transformer's work between space and time. · [Code](https://github.com/google-research/scenic) · [Weights](https://huggingface.co/google/vivit-b-16x2-kinetics400)
- [VideoMAE](https://arxiv.org/abs/2203.12602) (2022) - Masks 90% or more of a video and reconstructs it. · [Code](https://github.com/MCG-NJU/VideoMAE) · [Weights](https://huggingface.co/MCG-NJU/videomae-base)
- [X-CLIP](https://arxiv.org/abs/2208.02816) (2022) - Adds communication between frames and video-conditioned text prompts to CLIP for action recognition. · [Archived code](https://github.com/microsoft/VideoX/tree/master/X-CLIP) · [Weights](https://huggingface.co/microsoft/xclip-base-patch16-zero-shot)
- [VideoMAE V2](https://arxiv.org/abs/2303.16727) (2023) - Scales VideoMAE by masking the decoder as well. · [Code](https://github.com/OpenGVLab/VideoMAEv2) · [Weights](https://huggingface.co/OpenGVLab/VideoMAEv2-giant)
- [LanguageBind](https://arxiv.org/abs/2310.01852) (2023) - Uses a shared language encoder to align video with images, audio, depth and thermal inputs. · [Code](https://github.com/PKU-YuanGroup/LanguageBind) · [Weights](https://huggingface.co/LanguageBind/LanguageBind_Video)
- [VideoPrism](https://arxiv.org/abs/2402.13217) (2024) - Learns from 36M captioned videos and 582M clips with noisy text, so one frozen model can serve many video tasks. · [Code](https://github.com/google-deepmind/videoprism) · [Weights](https://huggingface.co/google/videoprism-base-f16r288)
- [InternVideo2](https://arxiv.org/abs/2403.15377) (2024) - Combines masked modeling, multimodal contrastive learning and next-token prediction. · [Code](https://github.com/OpenGVLab/InternVideo) · [Gated weights](https://huggingface.co/OpenGVLab/InternVideo2-Stage2_1B-224p-f4)
- [V-JEPA](https://arxiv.org/abs/2404.08471) (2024) - Learns video features by predicting masked regions in feature space. · [Code](https://github.com/facebookresearch/jepa) · [Weights](https://github.com/facebookresearch/jepa#pretrained-models)
- [V-JEPA 2](https://arxiv.org/abs/2506.09985) (2025) - Scales V-JEPA on over 1M hours of video and extends it to robot planning. · [Code](https://github.com/facebookresearch/vjepa2) · [Weights](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256)
- [PE-AV](https://arxiv.org/abs/2512.19687) (2025) - Embeds video, audio and text in a shared space for retrieval with or without a soundtrack. · [Code](https://github.com/facebookresearch/perception_models) · [Weights](https://huggingface.co/facebook/pe-av-large)
- [OneVision-Encoder](https://arxiv.org/abs/2602.08683) (2026) - Borrows from video codecs to spend compute on the parts of a video that change. · [Code](https://github.com/EvolvingLMMs-Lab/OneVision-Encoder) · [Weights](https://huggingface.co/lmms-lab-encoder/onevision-encoder-large)
- [OmniStream](https://arxiv.org/abs/2603.12265) (2026) - A causal backbone that processes video frame by frame for perception, reconstruction and action. · [Code](https://github.com/Go2Heart/OmniStream) · [Weights](https://huggingface.co/StreamFormer/OmniStream)
- [V-JEPA 2.1](https://arxiv.org/abs/2603.14482) (2026) - Trains on visible and masked tokens to preserve local detail across space and time. · [Code](https://github.com/facebookresearch/vjepa2) · [Weights](https://github.com/facebookresearch/vjepa2#v-jepa-21-pretrained-checkpoints)
- [Mage-ViT](https://arxiv.org/abs/2607.24904) (2026) - Uses motion vectors and residuals from the video codec to keep whole anchor frames and only the patches that change in between. Trained from scratch without labels. · [Code](https://github.com/microsoft/Mage/tree/main/mage_vl) · [Weights](https://huggingface.co/microsoft/Mage-ViT)
- [MoE-ViE](https://arxiv.org/abs/2608.17402) (2026) - Applies fine-grained mixture-of-experts to image and video encoding. · [Code](https://github.com/facebookresearch/moe_vie) · [Weights](https://huggingface.co/facebook/MoEViE-H14-448)
- [LeVJEPA](https://arxiv.org/abs/2608.27395) (2026) - Drops video tokens during pretraining and uses a regularized prediction objective to prevent representation collapse. · [Code](https://github.com/MLO-lab/LeVJEPA) · [Weights](https://huggingface.co/galilai-group/LeVJEPA-VideoMix-Large)
- [CoVisco](https://arxiv.org/abs/2609.39924) (2026) - Uses motion data from the video codec and sums up each segment in a few learned tokens, so long videos cost less to process. · [Code](https://github.com/ernie-research/CoVisco) · [Weights](https://huggingface.co/ernie-research/CoVisco-L-14)
- [Ocula](https://arxiv.org/abs/2612.02359) (2026) - Uses what it has seen so far to decide where to look next, with fine detail there and a coarse view of the rest. · [Code](https://github.com/hku-sail/Ocula) · [Adapter](https://huggingface.co/Ocula-ASP/Ocula-Qwen3-VL-4B) · [Base model](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17)
- [CausalViT](https://arxiv.org/abs/2612.11463) (2026) - Processes video frame by frame with a fixed amount of memory for past frames, even over millions of tokens.

### Feature Upsampling

Turn low-resolution encoder features into sharp, pixel-level ones.

- [FeatUp](https://arxiv.org/abs/2403.10516) (2024) - Uses multiple views of the same image to reconstruct a higher-resolution feature map. · [Code](https://github.com/mhamilton723/FeatUp)
- [FeatSharp](https://arxiv.org/abs/2502.16025) (2025) - Combines several views of an image to sharpen features at low cost. · [Code](https://github.com/NVlabs/FeatSharp)
- [LoftUp](https://arxiv.org/abs/2504.14032) (2025) - A coordinate-based upsampler that uses the original image as a guide. · [Code](https://github.com/andrehuang/loftup) · [Weights](https://huggingface.co/haiwen/loftup-dinov2b)
- [JAFAR](https://arxiv.org/abs/2506.11136) (2025) - A lightweight attention-based upsampler for any output resolution. · [Code](https://github.com/PaulCouairon/JAFAR) · [Weights](https://github.com/PaulCouairon/JAFAR#-available-models)
- [AnyUp](https://arxiv.org/abs/2510.12764) (2025) - Upsamples a feature grid to a chosen resolution without fitting a new model for each backbone. · [Code](https://github.com/wimmerth/anyup)
- [NAF](https://arxiv.org/abs/2511.18452) (2025) - Uses local attention guided by a high-resolution image to upsample feature maps across backbones. · [Code](https://github.com/valeoai/NAF)

## Retrieval and Matching

### Instance and Place Retrieval

Use a global descriptor to find photos of the same object or place, even when the viewpoint or lighting changes.

- [NetVLAD](https://arxiv.org/abs/1511.07247) (2015) - Pools local features into a single descriptor trained to recognize the same place from different viewpoints. · [Code](https://github.com/Relja/netvlad)
- [GeM](https://arxiv.org/abs/1711.02512) (2017) - Learns how to pool a feature map into one image descriptor, ranging from averaging responses to keeping the strongest ones. · [Code](https://github.com/filipradenovic/cnnimageretrieval-pytorch)
- [DELG](https://arxiv.org/abs/2001.05027) (2020) - Uses one backbone for global image retrieval and local feature matching to verify the top results. · [Code](https://github.com/tensorflow/models/tree/master/research/delf) · [Weights](https://github.com/tensorflow/models/tree/master/research/delf#pre-trained-models)
- [AnyLoc](https://arxiv.org/abs/2308.00688) (2023) - Aggregates frozen patch features into place descriptors without training the backbone on location labels. · [Code](https://github.com/AnyLoc/AnyLoc)
- [SALAD](https://arxiv.org/abs/2311.15937) (2023) - Uses optimal transport to pool DINOv2 patches into a place descriptor and discard uninformative regions. · [Code](https://github.com/serizba/salad)
- [MegaLoc](https://arxiv.org/abs/2502.17237) (2025) - Trains one global descriptor on several datasets so it works for place recognition, landmark retrieval and visual localization. · [Code](https://github.com/gmberton/MegaLoc) · [Weights](https://huggingface.co/gberton/MegaLoc)

### Local Features

These models find keypoints in an image and describe each one, so the same point can be found in another photo. [LightGlue](https://github.com/cvg/LightGlue) matches features from SuperPoint, DISK and ALIKED.

- [SuperPoint](https://arxiv.org/abs/1712.07629) (2017) - Predicts keypoints and their descriptors together so that a matcher can associate points across views. · [Code](https://github.com/magicleap/SuperPointPretrainedNetwork) · [Weights](https://github.com/magicleap/SuperPointPretrainedNetwork/blob/master/superpoint_v1.pth)
- [D2-Net](https://arxiv.org/abs/1905.03561) (2019) - Computes a dense descriptor map first, then detects keypoints from peaks in those same features. · [Code](https://github.com/mihaidusmanu/d2-net) · [Weights](https://github.com/mihaidusmanu/d2-net#downloading-the-models)
- [DISK](https://arxiv.org/abs/2006.13566) (2020) - Learns where to detect keypoints and how to describe them by rewarding correct matches across views. · [Code](https://github.com/cvlab-epfl/disk) · [Weights](https://github.com/cvlab-epfl/disk/blob/master/depth-save.pth)
- [ALIKED](https://arxiv.org/abs/2304.03608) (2023) - Samples features at learned offsets around each keypoint, computing descriptors only at selected locations. · [Code](https://github.com/Shiaoming/ALIKED) · [Weights](https://github.com/Shiaoming/ALIKED/tree/main/models)
- [XFeat](https://arxiv.org/abs/2404.19174) (2024) - Extracts local descriptors with a lightweight convolutional network for sparse or semi-dense image matching. · [Code](https://github.com/verlab/accelerated_features) · [Weights](https://github.com/verlab/accelerated_features/blob/main/weights/xfeat.pt)

### Multimodal Retrieval

These models embed images, text and other inputs in one space, so you can search them together.

- [Nomic Embed Vision](https://arxiv.org/abs/2406.18587) (2024) - Maps images into the space of Nomic Embed Text v1.5 so they can share an index with existing text vectors. · [Weights](https://huggingface.co/nomic-ai/nomic-embed-vision-v1.5)
- [jina-clip-v2](https://arxiv.org/abs/2412.08802) (2024) - Embeds images and multilingual text in a shared space and supports shortening vectors to reduce storage. · [Weights](https://huggingface.co/jinaai/jina-clip-v2)
- [VLM2Vec-V2](https://arxiv.org/abs/2507.04590) (2025) - Extends instruction-based retrieval to videos and document pages. · [Code](https://github.com/TIGER-AI-Lab/VLM2Vec) · [Adapter](https://huggingface.co/VLM2Vec/VLM2Vec-V2.0) · [Base model](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct)
- [Qwen3-VL-Embedding](https://arxiv.org/abs/2601.04720) (2026) - Encodes text, images, video and mixed queries into a single vector per input for indexing and retrieval. · [Code](https://github.com/QwenLM/Qwen3-VL-Embedding) · [Weights](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B)
- [EmbeddingGemma 2](https://arxiv.org/abs/2610.37364) (2026) - Embeds text, images, video and audio in one space at a size suited to phones and laptops. You can load the model without the encoders you do not need. · [Weights](https://huggingface.co/google/embeddinggemma-2)
- [WeMM-Embedding-Omni](https://arxiv.org/abs/2612.15097) (2026) - Embeds interleaved inputs, including video with its soundtrack, and lets you shorten the output vectors to save index space. · [Code](https://github.com/Tencent/WeMM-Embedding) · [Weights](https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B)

## Encoders Built for Vision-Language Models

Vision towers designed or adapted for a specific multimodal model.

- [InternViT](https://arxiv.org/abs/2312.14238) (2023) - The original InternVL vision tower encodes 224 × 224 images with a 6B-parameter ViT. · [Code](https://github.com/OpenGVLab/InternVL) · [Weights](https://huggingface.co/OpenGVLab/InternViT-6B-224px)
- [OryxViT](https://arxiv.org/abs/2409.12961) (2024) - Encodes images and video at their native resolution. · [Code](https://github.com/Oryx-mllm/Oryx) · [Weights](https://huggingface.co/THUdyh/Oryx-ViT)
- [InternViT 2.5](https://arxiv.org/abs/2412.05271) (2024) - Continues training the 448-pixel vision tower through next-token prediction before multimodal fine-tuning. · [Code](https://github.com/OpenGVLab/InternVL) · [Weights](https://huggingface.co/OpenGVLab/InternViT-6B-448px-V2_5)
- [Qwen2.5-VL ViT](https://arxiv.org/abs/2502.13923) (2025) - Uses window attention for most layers to limit the cost of processing images at native resolution. · [Code](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py)
- [MoonViT](https://arxiv.org/abs/2504.07491) (2025) - A native-resolution encoder used in Kimi-VL, initialized from SigLIP. · [Code](https://huggingface.co/moonshotai/MoonViT-SO-400M/blob/main/modeling_moonvit.py) · [Weights](https://huggingface.co/moonshotai/MoonViT-SO-400M)
- [DeepEncoder](https://arxiv.org/abs/2510.18234) (2025) - Chains SAM and CLIP with a token compressor, introduced with DeepSeek-OCR. · [Code](https://github.com/deepseek-ai/DeepSeek-OCR) · [Weights](https://huggingface.co/deepseek-ai/DeepSeek-OCR)
- [DeepEncoder V2](https://arxiv.org/abs/2601.20552) (2026) - Replaces the CLIP stage of DeepEncoder with a small language model that reorders visual tokens by content, introduced with DeepSeek-OCR 2. · [Code](https://github.com/deepseek-ai/DeepSeek-OCR-2) · [Weights](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2)
- [Penguin-Encoder](https://arxiv.org/abs/2603.06569) (2026) - Starts the vision encoder from a text-only language model instead of CLIP. · [Code](https://github.com/tencent-ailab/Penguin-VL) · [Weights](https://huggingface.co/tencent/Penguin-Encoder)
- [LLaVA-UHD v4](https://arxiv.org/abs/2605.08985) (2026) - Compares slicing with global encoding and compresses tokens inside the ViT. · [Code](https://github.com/THUMAI-Lab/LLaVA-UHD-v4) · [Weights](https://huggingface.co/PhoenixGS/LLaVA-UHD-v4-8M)
- [Stateful Visual Encoder](https://arxiv.org/abs/2606.04433) (2026) - Lets the encoder see earlier images, so it can spot changes between them. · [Code](https://github.com/StatefulVisualEncoders/StatefulVisualEncoders)

## Domain-Specific Encoders

### Robotics

- [MVP](https://arxiv.org/abs/2203.06173) (2022) - Pretrains a ViT on egocentric images for motor control. · [Code](https://github.com/ir413/mvp)
- [R3M](https://arxiv.org/abs/2203.12601) (2022) - Learns a robot manipulation representation from human video. · [Archived code](https://github.com/facebookresearch/r3m)
- [VIP](https://arxiv.org/abs/2210.00030) (2022) - Learns a representation from human video that also serves as a reward signal. · [Archived code](https://github.com/facebookresearch/vip)
- [Voltron](https://arxiv.org/abs/2302.12766) (2023) - Combines masked reconstruction with language to learn robot representations from human video. · [Code](https://github.com/siddk/voltron-robotics)
- [VC-1](https://arxiv.org/abs/2303.18240) (2023) - Tests pretrained encoders on 17 robot tasks, finds that none wins them all, and releases one trained on first-person video and ImageNet. · [Code](https://github.com/facebookresearch/eai-vc) · [Weights](https://huggingface.co/facebook/vc1-large)
- [SPA](https://arxiv.org/abs/2410.08208) (2024) - Uses neural rendering to give a plain ViT 3D awareness. · [Code](https://github.com/HaoyiZhu/SPA) · [Weights](https://huggingface.co/HaoyiZhu/SPA)
- [DeFM](https://arxiv.org/abs/2601.18923) (2026) - Applies self-distillation to 60M depth images, for robots that rely on depth sensors. · [Code](https://github.com/leggedrobotics/defm) · [Weights](https://huggingface.co/leggedrobotics/defm)

### Medicine

- [BiomedCLIP](https://arxiv.org/abs/2303.00915) (2023) - CLIP trained on 15M figure-caption pairs from biomedical articles. · [Weights](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224)
- [MedSAM](https://arxiv.org/abs/2304.12306) (2023) - Fine-tunes SAM's image encoder and mask decoder on 1.57M image–mask pairs from 10 medical imaging modalities. · [Code](https://github.com/bowang-lab/MedSAM) · [Weights](https://huggingface.co/wanglab/medsam-vit-base)
- [CONCH](https://arxiv.org/abs/2307.12914) (2023) - An image-text model for pathology, trained on over 1.17M image-caption pairs. · [Code](https://github.com/mahmoodlab/CONCH) · [Gated weights](https://huggingface.co/MahmoodLab/CONCH)
- [PLIP](https://pubmed.ncbi.nlm.nih.gov/37592105/) (2023) - Fine-tunes CLIP on pathology images and descriptions that clinicians shared on public forums such as Twitter. · [Code](https://github.com/PathologyFoundation/plip) · [Weights](https://huggingface.co/vinid/plip)
- [UNI](https://arxiv.org/abs/2308.15474) (2023) - A self-supervised pathology encoder, trained on over 100M tissue patches from more than 100,000 slides. · [Code](https://github.com/mahmoodlab/UNI) · [Gated weights](https://huggingface.co/MahmoodLab/UNI)
- [RETFound](https://pubmed.ncbi.nlm.nih.gov/37704728/) (2023) - Learns from 1.6M unlabeled retinal images, then adapts to detecting eye diseases and predicting others such as heart failure. · [Code](https://github.com/rmaphoh/RETFound) · [Gated weights](https://huggingface.co/YukunZhou/RETFound_mae_natureCFP)
- [RAD-DINO](https://arxiv.org/abs/2401.10815) (2024) - Learns chest X-ray features through self-supervision without paired radiology reports. · [Weights](https://huggingface.co/microsoft/rad-dino)
- [CT-CLIP](https://arxiv.org/abs/2403.17834) (2024) - Aligns 3D chest CT scans with their radiology reports. · [Code](https://github.com/ibrahimethemhamamci/CT-CLIP) · [Gated weights](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE/tree/main/models/CT-CLIP-Related)
- [Prov-GigaPath](https://pubmed.ncbi.nlm.nih.gov/38778098/) (2024) - A pathology model that encodes whole slides as well as single tiles. · [Code](https://github.com/prov-gigapath/prov-gigapath) · [Gated weights](https://huggingface.co/prov-gigapath/prov-gigapath)
- [Merlin](https://arxiv.org/abs/2406.06512) (2024) - Learns from abdominal CT scans together with radiology reports and diagnosis codes. · [Code](https://github.com/StanfordMIMI/Merlin) · [Weights](https://huggingface.co/stanfordmimi/Merlin)
- [Virchow2](https://arxiv.org/abs/2408.00738) (2024) - Pathology encoders trained on 3.1M whole-slide images. · [Gated weights](https://huggingface.co/paige-ai/Virchow2)
- [MedSigLIP](https://arxiv.org/abs/2507.05201) (2025) - A medical image-text encoder, released with MedGemma. · [Code](https://github.com/Google-Health/medgemma) · [Gated weights](https://huggingface.co/google/medsiglip-448)

### Earth Observation

For mapping without running an encoder, use the [precomputed AlphaEarth embeddings](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL). Each 10 m pixel has a 64-dimensional vector for each year.

- [SatMAE](https://arxiv.org/abs/2207.08051) (2022) - Masked autoencoding for temporal and multispectral satellite images. · [Code](https://github.com/sustainlab-group/SatMAE) · [Weights](https://github.com/sustainlab-group/SatMAE#model-weights)
- [Scale-MAE](https://arxiv.org/abs/2212.14532) (2022) - Tells the encoder how much ground each image covers, so its features work across different scales. · [Code](https://github.com/bair-climate-initiative/scale-mae) · [Weights](https://github.com/bair-climate-initiative/scale-mae#pretrained-models)
- [RemoteCLIP](https://arxiv.org/abs/2306.11029) (2023) - Aligns satellite imagery with text so that natural-language queries can retrieve scenes. · [Code](https://github.com/ChenDelong1999/RemoteCLIP) · [Weights](https://huggingface.co/chendelong/RemoteCLIP)
- [CROMA](https://arxiv.org/abs/2311.00566) (2023) - Combines contrastive and masked learning on aligned radar and optical images. · [Code](https://github.com/antofuller/CROMA) · [Weights](https://huggingface.co/antofuller/CROMA)
- [DOFA](https://arxiv.org/abs/2403.15356) (2024) - Adapts one model to different sensors using their wavelengths. · [Code](https://github.com/zhu-xlab/DOFA) · [Weights](https://huggingface.co/earthflow/DOFA)
- [Prithvi-EO-2.0](https://arxiv.org/abs/2412.02732) (2024) - Trained on 4.2M global time series from NASA's Landsat and Sentinel-2 archive. · [Weights](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-600M)
- [AnySat](https://arxiv.org/abs/2412.14123) (2024) - One model for many resolutions, scales and sensors. · [Code](https://github.com/gastruc/AnySat) · [Weights](https://huggingface.co/g-astruc/AnySat)
- [Galileo](https://arxiv.org/abs/2502.09356) (2025) - Handles optical, radar, elevation and weather data, from small boats to glaciers. · [Code](https://github.com/nasaharvest/galileo) · [Weights](https://huggingface.co/nasaharvest/galileo)
- [TerraMind](https://arxiv.org/abs/2504.11171) (2025) - Can generate a missing type of satellite data from the others and use it as extra input. · [Code](https://github.com/IBM/terramind) · [Weights](https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-large)
- [AlphaEarth Foundations](https://arxiv.org/abs/2507.22291) (2025) - Turns many satellite sources into one embedding field for mapping with few labels.
- [OlmoEarth](https://arxiv.org/abs/2511.13655) (2025) - An open multimodal model of space and time, trained with masked modeling in latent space. · [Code](https://github.com/allenai/olmoearth_pretrain) · [Weights](https://huggingface.co/allenai/OlmoEarth-v1-Base)

### Biology

- [MegaDescriptor](https://arxiv.org/abs/2311.09118) (2023) - Tells individual animals apart across many species. Released with the WildlifeDatasets toolkit. · [Code](https://github.com/WildlifeDatasets/wildlife-datasets) · [Weights](https://huggingface.co/BVRA/MegaDescriptor-L-384)
- [BioCLIP](https://arxiv.org/abs/2311.18803) (2023) - A CLIP model for the tree of life, trained with taxonomic labels. · [Code](https://github.com/Imageomics/bioclip) · [Weights](https://huggingface.co/imageomics/bioclip)
- [CA-MAE](https://arxiv.org/abs/2404.10242) (2024) - Applies masked autoencoding to cell microscopy and accepts images with any number or order of channels. The linked OpenPhenom checkpoint is the public ViT-S/16 model. · [Code](https://github.com/recursionpharma/maes_microscopy) · [Weights](https://huggingface.co/recursionpharma/OpenPhenom)
- [BioCLIP 2](https://arxiv.org/abs/2505.23883) (2025) - Trains on 214M images of living things and finds that its features also reflect traits it was never taught, such as habitat and beak size. · [Code](https://github.com/Imageomics/bioclip-2) · [Weights](https://huggingface.co/imageomics/bioclip-2)

### Documents

- [Donut](https://arxiv.org/abs/2111.15664) (2021) - Pairs a Swin encoder with a text decoder that reads page images directly, without a separate OCR engine. · [Code](https://github.com/clovaai/donut) · [Weights](https://huggingface.co/naver-clova-ix/donut-base)
- [DiT](https://arxiv.org/abs/2203.02378) (2022) - Document Image Transformer. Applies BEiT-style masked prediction to 42M unlabeled page images. · [Code](https://github.com/microsoft/unilm/tree/master/dit) · [Weights](https://huggingface.co/microsoft/dit-base)
- [LayoutLMv3](https://arxiv.org/abs/2204.08387) (2022) - Masks words and image patches together and learns which words belong to each region of a page. · [Code](https://github.com/microsoft/unilm/tree/master/layoutlmv3) · [Weights](https://huggingface.co/microsoft/layoutlmv3-base)
- [ColPali](https://arxiv.org/abs/2407.01449) (2024) - Retrieves document pages by matching query tokens to patch embeddings, preserving layout, figures and tables. · [Code](https://github.com/illuin-tech/colpali) · [Adapter](https://huggingface.co/vidore/colpali-v1.3) · [Base model](https://huggingface.co/vidore/colpaligemma-3b-pt-448-base)
- [MonkeyOCRv2](https://arxiv.org/abs/2607.11562) (2026) - Compact encoders pretrained from scratch on 113M document samples. · [Code](https://github.com/Yuliang-Liu/MonkeyOCRv2) · [Weights](https://huggingface.co/zenosai/MonkeyOCRv2-B)

## Benchmarks and Analysis

Papers that test vision encoders, compare them or study how they behave.

- [Revisited Oxford and Paris](https://arxiv.org/abs/1803.11285) (2018) - Tests retrieval of the same landmark with revised labels, multiple difficulty levels and a large set of distractor images. · [Code](https://github.com/filipradenovic/revisitop)
- [VTAB](https://arxiv.org/abs/1910.04867) (2019) - Measures how well representations transfer to 19 varied tasks. · [Code](https://github.com/google-research/task_adaptation)
- [Winoground](https://arxiv.org/abs/2204.03162) (2022) - Tests whether an image–text model can pair two images with captions that contain the same words in a different order.
- [ARO](https://arxiv.org/abs/2210.01936) (2022) - Tests whether image–text models notice attributes, relations and word order, and finds that they often treat captions as bags of words. · [Code](https://github.com/mertyg/vision-language-models-are-bows)
- [DataComp](https://arxiv.org/abs/2304.14108) (2023) - Holds the CLIP training recipe fixed at each compute scale to measure how data selection affects transfer across 38 test sets. · [Code](https://github.com/mlfoundations/datacomp)
- [Battle of the Backbones](https://arxiv.org/abs/2310.19909) (2023) - A large comparison of pretrained backbones across vision tasks. · [Code](https://github.com/hsouri/Battle-of-the-Backbones)
- [Eyes Wide Shut](https://arxiv.org/abs/2401.06209) (2024) - Exposes simple visual patterns that CLIP-based models miss, and introduces MMVP. · [Code](https://github.com/tsb0601/MMVP)
- [Prismatic VLMs](https://arxiv.org/abs/2402.07865) (2024) - Tests how the choice of vision encoder and other design decisions affect vision-language models. · [Code](https://github.com/TRI-ML/prismatic-vlms)
- [Probe3D](https://arxiv.org/abs/2404.08636) (2024) - Tests how much 3D structure visual foundation models understand. · [Code](https://github.com/mbanani/probe3d)
- [The Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987) (2024) - Argues that vision and language models converge to similar representations as they grow. · [Code](https://github.com/minyoungg/platonic-rep)
- [Cambrian-1](https://arxiv.org/abs/2406.16860) (2024) - Compares more than 20 vision encoders inside multimodal language models. · [Code](https://github.com/cambrian-mllm/cambrian)
- [Eagle](https://arxiv.org/abs/2408.15998) (2024) - Compares ways to combine several vision encoders in one multimodal model. · [Code](https://github.com/NVlabs/Eagle)
- [MIEB](https://arxiv.org/abs/2504.10471) (2025) - Compares 50 image and image–text embedding models on 130 tasks across 38 languages, including retrieval, clustering and visual question answering. · [Code](https://github.com/embeddings-benchmark/mteb)
- [RAE](https://arxiv.org/abs/2510.11690) (2025) - Compares frozen encoders for image reconstruction and generation. · [Code](https://github.com/bytetriper/RAE) · [Weights](https://huggingface.co/nyu-visionx/RAE-collections)
- [MMEB-V3](https://arxiv.org/abs/2604.23321) (2026) - Evaluates multimodal embeddings across text, images, video and audio, including queries that combine modalities. · [Code](https://github.com/TIGER-AI-Lab/VLM2Vec)
- [Scaling Laws for Encoder-Free Pretraining](https://arxiv.org/abs/2609.35457) (2026) - Compares how model size and training compute affect multimodal learning with and without a pretrained vision encoder.
- [RAVEL](https://arxiv.org/abs/2610.05413) (2026) - Predicts how well an encoder will work in a multimodal model without training one. · [Code](https://github.com/JuntaoTang/MLLM-VisionEncoder-Eval)
- [Unbundling Multimodal Vision Encoding](https://arxiv.org/abs/2611.17334) (2026) - Separates the effects of pretraining, extra capacity and placement of the vision encoder.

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

Missing a checkpoint or found a better source? [Suggest an entry or correction](CONTRIBUTING.md). Each linked project has its own terms.

[Back to contents](#contents)
