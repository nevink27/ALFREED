# create_dummy_vad.py

import numpy as np
from kaldiio import ReadHelper, WriteHelper

feats_scp = 'data/train_ssl_feats/feats.scp'
vad_ark = 'data/train_ssl_feats/vad.ark'
vad_scp = 'data/train_ssl_feats/vad.scp'

with ReadHelper(f'scp:{feats_scp}') as reader, \
     WriteHelper(f'ark,scp:{vad_ark},{vad_scp}') as writer:
    for utt_id, feat in reader:
        num_frames = feat.shape[0]
        vad_vec = np.ones((num_frames,), dtype=np.float32)
        writer(utt_id, vad_vec)
