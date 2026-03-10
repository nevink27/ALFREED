#!/bin/bash

# Copyright
# Apache 2.0

# Configuration
nj=30
cmd="run.pl"
stage=0
num_gselect=20
min_post=0.025

echo "$0 $@"  # Print command line

if [ -f path.sh ]; then . ./path.sh; fi
. parse_options.sh || exit 1;

if [ $# != 4 ]; then
  echo "Usage: $0 <extractor-dir> <data> <ivector-dir> <ivector-filename-prefix>"
  exit 1;
fi

srcdir=$1
data=$2
dir=$3
ivector_fol=$4

for f in $srcdir/final.ie $srcdir/final.ubm $data/feats.scp; do
  [ ! -f $f ] && echo "$0: no such file $f" && exit 1
done

mkdir -p $dir/log
sdata=$data/split$nj
utils/split_data.sh $data $nj || exit 1

if [ $stage -le 0 ]; then
  echo "$0: extracting iVectors"
  dubm="fgmm-global-to-gmm $srcdir/final.ubm -|"

  $cmd JOB=1:$nj $dir/log/extract_ivectors.JOB.log \
    gmm-gselect --n=$num_gselect "$dubm" scp:$sdata/JOB/feats.scp ark:- \| \
    fgmm-global-gselect-to-post --min-post=$min_post $srcdir/final.ubm ark:- ark:- \| \
    ivector-extract-conv --verbose=2 $srcdir/final.ie scp:$sdata/JOB/feats.scp ark:- \
      ark,scp:$dir/ivector.$ivector_fol.JOB.ark,$dir/ivector.$ivector_fol.JOB.scp || exit 1
fi

if [ $stage -le 1 ]; then
  echo "$0: combining iVectors across jobs"
  for j in $(seq $nj); do
    cat $dir/ivector.$ivector_fol.$j.scp || exit 1
  done > $dir/ivector.scp
fi
