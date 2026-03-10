#!/bin/bash

# Load Kaldi paths
. ./path.sh

# ======== CONFIGURATION ========
nj=1  # number of parallel jobs (set >1 if large data + split ready)
cmd=run.pl

feats=data/train_ssl_feats
output=exp/ivectors_train_ssl
extractor=exp/extractor_ssl

# ======== PREPARATION ========
mkdir -p $output/log

# ======== STEP 1: Gaussian selection ========
$cmd JOB=1:$nj $output/log/gselect.JOB.log \
  fgmm-gselect --n=20 $extractor/final.ubm \
  scp:$feats/feats.scp ark:$output/gselect.JOB.ark || exit 1

# ======== STEP 2: Convert selection to posterior probabilities ========
$cmd JOB=1:$nj $output/log/post.JOB.log \
  fgmm-global-gselect-to-post $extractor/final.ubm \
  scp:$feats/feats.scp ark:$output/gselect.JOB.ark \
  ark:$output/post.JOB.ark || exit 1

# ======== STEP 3: Extract i-vectors ========
$cmd JOB=1:$nj $output/log/stats.JOB.log \
  ivector-extract --verbose=2 $extractor/final.ie \
  scp:$feats/feats.scp ark:$output/post.JOB.ark \
  ark,scp:$output/ivector.JOB.ark,$output/ivector.JOB.scp || exit 1

# ======== STEP 4: Combine per-job .scp files ========
cat $output/ivector.*.scp > $output/ivector.scp
