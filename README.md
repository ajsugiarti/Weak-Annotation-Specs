# Weak-Annotation-Specs
Using weak annotation for deep learning training for specular reflection detection.
This work was published as part of [conference paper](https://link.springer.com/chapter/10.1007/978-3-032-11381-8_1)

Please also check our newest BioSpecular [dataset](https://zenodo.org/records/19002623).
In this dataset, we provide lung tissue images with and without specular reflectios which were obtained using our specially designed probe. The weak annotation work was used to weakly annotate the Keyframe subdataset in this dataset. The weakly annotated keyframes was further used to finetune ResUNet++ to detect specular reflections in the rest of the BioSpecular dataset.


## UPDATE ResUNet Checkpoint
Checkpoints for ResUNet++ is provided in [the ckpt folder](ResUNetPlusPlus/resunet_torch_ckpt/).

| ResUNet++ CKPT | Description |
| --- | --- |
| EndoSRR_mask_512x512_exp1 | Trained using provided annotation in EndoSRR. |
| EndoSRR_Kmeans | Trained using EndoSRR data annotated with Kmeans clustering. |
| EndoSRR_Histogram | Trained using EndoSRR data annotated with Histogram thresholding. |
| Biospecular | Finetuned in Biospecular "Keyframes" dataset which was annotated using Kmeans clustering. |

## Cite
If you find this work useful, please cite using the following
```
@InProceedings{weakAnnotation,
author="Sugiarti, Annisa J.
and Burke, Ray
and del Rinc{\'o}n, Jes{\'u}s Mart{\'i}nez
and S{\o}rensen, Simon T.",
editor="Rodol{\`a}, Emanuele
and Galasso, Fabio
and Masi, Iacopo",
title="Automated Specular Reflection Detection Using Weak Annotation for Deep Learning Training",
booktitle="Image Analysis and Processing - ICIAP 2025 Workshops",
year="2026",
publisher="Springer Nature Switzerland",
address="Cham",
pages="5--16",
isbn="978-3-032-11381-8"
}
```

## Acknowledgement
Our code is based on [EndoSRR](https://github.com/Tobyzai/EndoSRR/tree/master) and [ResUNet++](https://github.com/DebeshJha/ResUNetplusplus)