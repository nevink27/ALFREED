#!/bin/bash

# Modified i-vector extractor training script WITHOUT post-to-weight

stage=-1
nj=1
cmd=run.pl

. ./path.sh
. parse_options.sh || exit 1;

if [ $# -ne 3 ]; then
  echo "Usage: $0 <diag-ubm> <data-dir> <extractor-dir>"
  exit 1
fi

ubm=$1
data=$2
dir=$3

mkdir -p $dir/log

# Split data
if [ $stage -le -1 ]; then
  echo "$0: Splitting data into $nj jobs..."
  utils/split_data.sh --per-utt $data $nj || exit 1;
fi

# Gaussian selection and posterior computation
if [ $stage -le 0 ]; then
  echo "$0: Doing Gaussian selection and posterior computation"
  $cmd JOB=1:$nj $dir/log/post.JOB.log \
    gmm-global-get-post $ubm scp:${data}/split$nj/JOB/feats.scp ark:- \| \
    copy-post ark:- ark,scp:$dir/post.JOB.ark,$dir/post.JOB.scp || exit 1;
fi

# Accumulate stats
if [ $stage -le 1 ]; then
  echo "$0: Accumulating stats"
  $cmd JOB=1:$nj $dir/log/acc.JOB.log \
    ivector-extractor-acc-stats $ubm \
      scp:${data}/split$nj/JOB/feats.scp \
      scp:$dir/post.JOB.scp \
      $dir/acc.JOB || exit 1;
fi

# Sum stats and train extractor
if [ $stage -le 2 ]; then
  echo "$0: Training extractor"
  ivector-extractor-sum-accs $dir/acc.* $dir/final.ie || exit 1;
fi

echo "$0: i-vector extractor training done"
