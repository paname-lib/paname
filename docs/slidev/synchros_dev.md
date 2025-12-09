---
title: Paname python lib
author: PEReN
#date: dd/mm/2025  # today by default

transition: fade-out
fonts: # cf. https://sli.dev/custom/fonts.html
  sans: Marianne
  serif: Spectral
theme: frankfurt
mdc: true  # cf. https://sli.dev/features/mdc
drawings:
  persist: false  # cf. https://sli.dev/guide/drawing.html#persist-drawings
# for code blocks
highlighter: shiki
lineNumbers: true

# Gestion du temps --> passer `?time=MIN` en query-string
addons:
  - slidev-addon-rabbit
rabbit:
  slideNum: false

class: text-center
hideInToc: true
---

<style>
  .slidev-page-1 {
    background-image: url();
    background-size: cover;
    background-position: center;
  }
</style>

<!-- 'https://upload.wikimedia.org/wikipedia/commons/thumb/a/a2/Louvre_Courtyard%2C_Looking_West.jpg/2560px-Louvre_Courtyard%2C_Looking_West.jpg' -->

<gouv-logo-tl width=150 />

<br class="mb-2" />

# PANAME

<br /> Assess conformity of ML models to TGPD 

<br /> ANSSI, CNIL, INRIA, PEReN


<!-- [^dev]: Benh LIEU SONG (Flickr) — Louvre Courtyard, Looking West (CC BY-SA 4.0) -->
<!-- <code-repo-br project="2025-paname/paname" /> -->



---
section: Examples
---

# Attacks

- MIA
  - Loss
  - AttackModel 
  - RMIA 
  - RAMIA 
- MIA Text specific
  - SPV-MIA
  - Neighboor Loss 
- Reconstruction (=Model Inversion)
  - Gradients (Geiping 2020)


---

# Model access requirement


- MIA
  - Loss : Loss
  - Neighboor Loss : Loss
  - AttackModel : Loss, Logit, Gradient ...
  - RMIA : Logit
  - RAMIA : Logit
- Reconstruction (=Model Inversion)
  - InvertingGradients  : Gradients


---

# Data transformation pipeline access requirement

```mermaid

X




```




---
section: Synchro Dev 4/12/25
---

# Synchros Dev

- Standardize access to model : `get_loss` -> Use `Mixin` rather than `Protocol`
