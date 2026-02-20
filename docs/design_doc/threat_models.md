<!--
# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT
-->

- Model Access
  - WB
  - BB
  - Label Only : HopSkipJump : distance to decision boundary (distance to targe model failure on given sample)
    - Continuous data only (image, text embedding, continuous tabular)
    - Close to perturbation P but not only before the preprocessing
    - With shadow models, can we use shadow boundary as initialization point for HSJ ?0


- Online / Offline
  - LoRA-Leak : https://huggingface.co/docs/transformers/peft


- LiRA Paper : 
  - Table III : augmentations on samples increase performance
  - Fig 11 : 
    - Still work relatively well with different/connex architecture & optimizer
    - Performance quickly degrades with different pre-processing. (Can we guess / check it a-posteriori ?)
  - Fig 12 : 
    - Still works in a real-life scenario, with connex architectures
  - Fig 13 : 
    - Works better on OOD samples (model has to overfit them ?)
  - Fig 15 : 
    - Works as well on logits as on gradients