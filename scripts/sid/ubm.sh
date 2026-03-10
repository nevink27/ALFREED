#!/bin/bash
# Train Diagonal UBM + Full UBM in one run
# Author: You (based on Kaldi scripts)

# ---------------- CONFIG ----------------
nj=8
cmd=run.pl
stage=0
diag_iters=4
full_iters=4
num_gselect=20
subsample=5
cleanup=true
# --------------------------------------

echo "$0 $@"

[ -f ./path.sh ] && . ./path.sh
. parse_options.sh || exit 1

if [ $# != 3 ]; then
  echo "Usage: $0 <data> <num-gauss> <exp-dir>"
  echo "Example:"
  echo "  $0 data/train 512 exp/ubm_512"
  exit 1
fi

data=$1
num_gauss=$2
expdir=$3

diagdir=$expdir/diag_ubm
fulldir=$expdir/full_ubm

mkdir -p $expdir

echo "=============================="
echo " Training Diagonal UBM"
echo "=============================="

sid/train_diag_ubm_mini.sh \
  --nj $nj \
  --cmd "$cmd" \
  --num-iters $diag_iters \
  --stage $stage \
  $data $num_gauss $diagdir || exit 1

echo "✔ Diagonal UBM done: $diagdir/final.dubm"
echo

echo "=============================="
echo " Training Full UBM"
echo "=============================="

sid/train_full_ubm_mini.sh \
  --nj $nj \
  --cmd "$cmd" \
  --num-iters $full_iters \
  --stage $stage \
  $data $diagdir $fulldir || exit 1

echo "✔ Full UBM done: $fulldir/final.ubm"
echo

echo "=============================="
echo " UBM Training Completed"
echo "=============================="
echo "Diagonal UBM : $diagdir/final.dubm"
echo "Full UBM     : $fulldir/final.ubm"
