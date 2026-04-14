# Summary

Code : https://github.com/NVlabs/SegFormer
Paper : https://arxiv.org/pdf/2105.15203

Available at : 
- MMSegmentation : https://github.com/open-mmlab/mmsegmentation/tree/master/configs/segformer
- Huggingface Model : https://huggingface.co/nvidia/segformer-b5-finetuned-cityscapes-1024-1024

# Zoom on some Information


## Model in Huggingface

SegFormer (b5-sized) model fine-tuned on CityScapes

SegFormer model fine-tuned on CityScapes at resolution 1024x1024. It was introduced in the paper SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers by Xie et al. and first released in this repository.

Disclaimer: The team releasing SegFormer did not write a model card for this model so this model card has been written by the Hugging Face team.
Model description

SegFormer consists of a hierarchical Transformer encoder and a lightweight all-MLP decode head to achieve great results on semantic segmentation benchmarks such as ADE20K and Cityscapes. The hierarchical Transformer is first pre-trained on ImageNet-1k, after which a decode head is added and fine-tuned altogether on a downstream dataset.
Intended uses & limitations

You can use the raw model for semantic segmentation. See the model hub to look for fine-tuned versions on a task that interests you.
How to use

Here is how to use this model to classify an image of the COCO 2017 dataset into one of the 1,000 ImageNet classes:

Examples of use  

```python
from transformers import SegformerFeatureExtractor, SegformerForSemanticSegmentation
from PIL import Image
import requests

feature_extractor = SegformerFeatureExtractor.from_pretrained("nvidia/segformer-b5-finetuned-cityscapes-1024-1024")
model = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b5-finetuned-cityscapes-1024-1024")

url = "http://images.cocodataset.org/val2017/000000039769.jpg"
image = Image.open(requests.get(url, stream=True).raw)

inputs = feature_extractor(images=image, return_tensors="pt")
outputs = model(**inputs)
logits = outputs.logits  # shape (batch_size, num_labels, height/4, width/4)
```

## Technical Documentation

Paper available as in paper_SegFormer.pdf (or see online)

Details on training : 

Implementation details: We used the mmsegmentation1 codebase and train on a server with 8 Tesla
V100. We pre-train the encoder on the Imagenet-1K dataset and randomly initialize the decoder.
During training, we applied data augmentation through random resize with ratio 0.5-2.0, random
horizontal flipping, and random cropping to 512 × 512, 1024×1024, 512 × 512 for ADE20K,
Cityscapes and COCO-Stuff, respectively. Following [9] we set crop size to 640 × 640 on ADE20K
for our largest model B5. We trained the models using AdamW optimizer for 160K iterations on
ADE20K, Cityscapes, and 80K iterations on COCO-Stuff. Exceptionally, for the ablation studies, we
trained the models for 40K iterations. We used a batch size of 16 for ADE20K and COCO-Stuff, and
a batch size of 8 for Cityscapes. The learning rate was set to an initial value of 0.00006 and then used
a “poly” LR schedule with factor 1.0 by default. For simplicity, we did not adopt widely-used tricks
such as OHEM, auxiliary losses or class balance loss. During evaluation, we rescale the short side
of the image to training cropping size and keep the aspect ratio for ADE20K and COCO-Stuff. For
Cityscapes, we do inference using sliding window test by cropping 1024 × 1024 windows. We report
semantic segmentation performance using mean Intersection over Union (mIoU)