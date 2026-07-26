#!/bin/bash
# test a model to segment abdominal/cardiac
GPUID1=0
export CUDA_VISIBLE_DEVICES=$GPUID1

###### Shared configs ######
DATASET='ABDOMEN_CT'
NWORKER=16
ALL_EV=(0 1 2 3 4) # 5-fold cross validation (0, 1, 2, 3, 4)
TEST_LABEL=[1,2,3,6]
SEED=2025

N_PART=3 # defines the number of chunks for evaluation
ALL_SUPP=(2) # CHAOST2: 0-4, CMR: 0-7
echo '========================================================================'

for EVAL_FOLD in "${ALL_EV[@]}"
do
    PREFIX="test_${DATASET}_cv${EVAL_FOLD}"
    echo $PREFIX
    LOGDIR="./results/FSCMNet_Abd_MR2CT"

    if [ ! -d $LOGDIR ]
    then
      mkdir -p $LOGDIR
    fi
    for SUPP_IDX in "${ALL_SUPP[@]}"
    do
      # RELOAD_PATH='please feed the absolute path to the trained weights here' # path to the reloaded model
      RELOAD_MODEL_PATH="./exps_train_on_ABDOMEN_MR_FSCMNet/CDFS_train_ABDOMEN_MR_cv${EVAL_FOLD}/1/snapshots/39000.pth"

      python3 test.py with \
      mode="test" \
      dataset=$DATASET \
      num_workers=$NWORKER \
      n_steps=$NSTEP \
      eval_fold=$EVAL_FOLD \
      supp_idx=$SUPP_IDX \
      test_label=$TEST_LABEL \
      seed=$SEED \
      n_part=$N_PART \
      reload_model_path=$RELOAD_MODEL_PATH \
      path.log_dir=$LOGDIR
  done
done






