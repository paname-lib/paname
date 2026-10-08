<!--
# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense
-->

# Tests Jean Zay

## Préparation du conteneur Singularity

Le conteneur Singularity contenant la lib et ses dépendances est accessible dans le stockage partagé du groupe ```$ALL_CCFRWORK```. Pour pouvoir lancer des jobs vous devez le copier dans l'espace d'exécution autorisé ([voir docs](http://www.idris.fr/docs/jean-zay/environnement/conteneurs)):

```bash
idrcontmgr cp $ALL_CCFRWORK/paname.sif
```

## Lancement d'un job

Un exemple minimal est disponible dans ```examples/jean-zay```. Après l'avoir upload sur Jean Zay vous pouvez l'exécuter via:

```bash
cd jean-zay #le dossier que vous avez upload via scp ou rsync
sbatch run.slurm
```
## Construction du conteneur

La librairie est actuellement directement build dans le conteneur Singularity lors de sa construction. Pour construire un conteneur avec une version plus récente de Paname vous devez [installer Singularity](https://docs.sylabs.io/guides/3.0/user-guide/installation.html) sur votre machine puis:

```bash
cd paname #dossier racine de la lib
sudo singularity build paname.sif paname.def
```

Si vous avez une erreur de type ```No space left on device```, il est probable que singularity surcharge ```/tmp```. Vous pouvez rediriger le cache et les fichiers temporaires de Singularity (par exemple dans des dossiers dédiés directement dans ```$HOME```): 

```bash
mkdir -p ~/singularity_tmp ~/singularity_cache
sudo env SINGULARITY_CACHEDIR=$HOME/singularity_cache singularity build --tmpdir $HOME/singularity_tmp paname.sif paname.def
```