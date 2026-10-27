<!--
# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense
-->

# Tests Jean Zay

Les machines front sont connectés à internet, vous pouvez pull la lib (dans ```$WORK``` de préférence).

## Préparation du conteneur Singularity

Le conteneur Singularity contenant ```uv``` correctement configuré est accessible dans le stockage partagé du groupe ```$ALL_CCFRWORK```. Pour pouvoir lancer des jobs vous devez le copier dans l'espace d'exécution autorisé ([voir docs](http://www.idris.fr/docs/jean-zay/environnement/conteneurs)):

```bash
idrcontmgr cp $ALL_CCFRWORK/paname.sif
```

## Lancement d'une session interactive

Pour développer, vous aurez probablement besoin d'une session interactive. Vous pouvez allouer un noeud avec GPU pour 12 heures en utilisant:

```bash
cd examples/jean-zay/
sbatch allocate.slurm
```
Lorsque votre job est lancé (```squeue --me``` pour vérifier), vous pouvez vous y connecter interactivement en utilisant ```srun --pty --jobid $JOBID /bin/bash``` en remplaçant ```$JOBID``` par l'ID de votre job.

Une fois connecté au job, vous pouvez exécuter des commandes singularity pour lancer vos scripts, par exemple:

```bash
module load singularity
cd minimal_test/
singularity exec --bind $PWD,$PWD/../../../:/app,$ALL_CCFRWORK/models/,$ALL_CCFRWORK/datasets/ -H $PWD --nv $SINGULARITY_ALLOWED_DIR/paname.sif uv run minimal_test.py
```

## Lancement d'un job

Un exemple minimal de job sans mode interactif est disponible dans ```examples/jean-zay```. Vous pouvez l'exécuter via:

```bash
cd examples/jean-zay/minimal_test/
sbatch run.slurm
```

## Construction du conteneur

Pour construire un conteneur (cas très spécifique, probablement pas besoin de le faire pendant les tests) vous devez [installer Singularity](https://docs.sylabs.io/guides/3.0/user-guide/installation.html) sur votre machine puis:

```bash
cd paname #dossier racine de la lib
sudo singularity build paname.sif paname.def
```

Si vous avez une erreur de type ```No space left on device```, il est probable que Singularity surcharge ```/tmp```. Vous pouvez rediriger le cache et les fichiers temporaires de Singularity (par exemple dans des dossiers dédiés directement dans ```$HOME```): 

```bash
mkdir -p ~/singularity_tmp ~/singularity_cache
sudo env SINGULARITY_CACHEDIR=$HOME/singularity_cache singularity build --tmpdir $HOME/singularity_tmp paname.sif paname.def
```