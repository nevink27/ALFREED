#!/bin/bash

. ./path.sh

nj=1
cmd=run.pl

feats=data/test_ssl     # <-- test data folder
output=exp/ivectors_test_ssl
extractor=exp/extractor_ssl   # already trained i-vector extractor

mkdir -p $output/log

# Step 1: Gaussian selection using FullGMM
$cmd JOB=1:$nj $output/log/gselect.JOB.log \
  fgmm-gselect --n=20 $extractor/final.ubm scp:$feats/feats.scp ark:$output/gselect.JOB.ark

# Step 2: Gaussian selection to posteriors
$cmd JOB=1:$nj $output/log/post.JOB.log \
  fgmm-global-gselect-to-post $extractor/final.ubm scp:$feats/feats.scp ark:$output/gselect.JOB.ark ark:$output/post.JOB.ark

# Step 3: Extract i-vectors using posteriors
$cmd JOB=1:$nj $output/log/stats.JOB.log \
  ivector-extract --verbose=2 $extractor/final.ie \
  scp:$feats/feats.scp ark:$output/post.JOB.ark \
  ark,scp:$output/ivector.JOB.ark,$output/ivector.JOB.scp

# Combine i-vectors into a single scp
cat $output/ivector.*.scp > $output/ivector.scp
