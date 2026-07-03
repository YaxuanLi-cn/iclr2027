#!/bin/bash

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SEED=32
BATCH_SIZE=256
# Backbone (local dir or HuggingFace id). Supports ViT, DINOv2 and DINOv3.
# DINOv3 ViT-L/16 pretrained on satellite/aerial imagery (SAT-493M), domain-matched
# to the aerial tours frames. Requires transformers>=4.56 and HF license access.
MODEL_PATH='../models/dinov3_vitl_sat'

# AdamW optimization
LR=1e-4              # backbone (pretrained transformer body) peak lr
LR_REGRESSOR=1e-3    # new 5-ch patch-embed channels + MLP regression head
WD=0.05              # AdamW weight decay
HEAD_HIDDEN=512      # MLP regression head hidden width
DROPOUT=0.1          # MLP regression head dropout

# Coarse-estimation hyperparameters (tuned for ~2M pairs, single RTX 5090)
CONF_THRESH=0.3      # SuperGlue confidence threshold tau
GAUSS_SIGMA=3.0      # Gaussian bandwidth sigma (Eq.1)
DISP_SCALE=1.0       # displacement scale lambda (Eq.2)
DIST_GAMMA=20.0      # distance scale gamma (Eq.3); maps range [-132,132] to ~[-2,2]
ROT_WEIGHT=1.0       # rotation loss weight lambda (Eq.5)
SAVE_DIR='./checkpoints'  # where model weights are saved

# Optimization (ViT-L is ~2x slower/epoch than base; 3 epochs bounds wall-clock)
EPOCHS=3

# Live quick test during training
QUICK_EVAL_FREQ=100          # run a quick test every N iters (<=0 disables)
QUICK_EVAL_N=1000            # number of (first) test samples for the quick test
CURVE_PATH='./training_curves.png'      # live loss / quick-test curve figure
HISTORY_PATH='./quick_eval_history.json' # recorded quick-test history

TRAIN_IMAGE='../pairUAV/tours'
TRAIN_JSON='../pairUAV/train'

TEST_IMAGE='../pairUAV/tours'
TEST_JSON='../pairUAV/test'

# Train and test share the same tours images, so they share one matches dir
MATCH='./matches_data'

python train.py \
    --seed $SEED \
    --batch_size $BATCH_SIZE \
    --epochs $EPOCHS \
    --lr $LR \
    --lr_regressor $LR_REGRESSOR \
    --wd $WD \
    --head_hidden $HEAD_HIDDEN \
    --dropout $DROPOUT \
    --model_path $MODEL_PATH \
    --conf_thresh $CONF_THRESH \
    --gauss_sigma $GAUSS_SIGMA \
    --disp_scale $DISP_SCALE \
    --dist_gamma $DIST_GAMMA \
    --rot_weight $ROT_WEIGHT \
    --save_dir $SAVE_DIR \
    --train_image_dir $TRAIN_IMAGE \
    --train_json_dir $TRAIN_JSON \
    --test_image_dir $TEST_IMAGE \
    --test_json_dir $TEST_JSON \
    --match_dir $MATCH \
    --quick_eval_freq $QUICK_EVAL_FREQ \
    --quick_eval_n $QUICK_EVAL_N \
    --curve_path $CURVE_PATH \
    --history_path $HISTORY_PATH 
