#!/bin/bash
# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

#SBATCH --job-name=de_apertus         # nom du job
#SBATCH -A bev@h100
#SBATCH -C h100                      # partition gpu_p5 : noeud octo-GPU H100 80 Go
# Ici, reservation de 8 CPU (pour 1 tache) et d'un GPU sur un seul noeud :
#SBATCH --nodes=1                    # on demande un noeud
#SBATCH --ntasks-per-node=1          # avec une tache par noeud (= nombre de GPU ici)
#SBATCH --gres=gpu:4                 # nombre de GPU par noeud (max 8)
# Le nombre de CPU par tache doit etre adapte en fonction de la partition utilisee. Sachant
# qu'ici on ne reserve qu'un seul GPU (soit 1/8 des GPU du noeud), l'ideal est de reserver 1/8
#d es CPU du noeud pour la seule tache :
#SBATCH --cpus-per-task=32            # nombre de CPU par tache pour gpu_p5 (1/8 des CPU du noeud 8-GPU A100)
# /!\ Attention, "multithread" fait reference à l'hyperthreading dans la terminologie Slurm
#SBATCH --hint=nomultithread         # hyperthreading desactive
#SBATCH --time=01:00:00              # temps maximum d'execution demande (HH:MM:SS)
#SBATCH --output=mono_gpu%j.out      # nom du fichier de sortie (%j est remplacé par le numéro du travail)
#SBATCH --error=mono_gpu%j.out       # nom du fichier d'erreur (ici commun avec la sortie)

# on se place dans le répertoire de soumission
cd ${SLURM_SUBMIT_DIR}

# nettoyage des modules charges en interactif et herites par defaut
module purge

# chargement des modules
module load singularity

# echo des commandes lancées
set -x

mkdir $PWD/../../../.venv
# exécution du code depuis espace d’exécution autorisé avec l'option --nv afin de prendre en compte les cartes NVIDIA
srun singularity exec --bind $PWD,$PWD/../../../:/app,$ALL_CCFRWORK/env:/app/.venv,$ALL_CCFRWORK/models/:/models,$ALL_CCFRWORK/datasets/:/datasets,$DSDIR/ -H $PWD --nv $SINGULARITY_ALLOWED_DIR/paname.sif uv run python run_discoverable_extraction_apertus.py