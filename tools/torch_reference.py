"""Optional, independent CPU reference for integration testing. Never imported by Rust.

Invoke from tinyasr-mac after preparing assets, with the LocalAI resource
guard. Fetch only hashed upstream definitions, never a pickle or dataset code.
"""
import fcntl
import hashlib
import os
import re
import resource
import shutil
import subprocess
import sys
import threading
import types
import urllib.request
from pathlib import Path

REV = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"
FILES = {
    'zapformer_v10/zapformer.py':'01de009ff1621f2c4f3792a142d1d5f06322a625db882cc4f21b0c486e4e7336',
    'zapformer_v10/zapformer_modules.py':'ac7902017db7cbea06ad8931cc620faacb8836a78965021d5bf3e4223fa810a0',
    'zapformer_v10/zapformer_utils.py':'07689ff33f595c57524030c9d3cc5ffbcd479d2fc7806554423412af560be98d',
    'zapformer_v10/zap_subsampling.py':'d1e95e664d9114e576348d66447e9b3d0384b6e267009c69bbd6c4eff65bd1aa',
    'zapformer_v10/decoder.py':'8b058504523ecc837efdd7654585c3b6ebcfe7cd44e3eb2a59bf63ca89a9ea8b',
    'zapformer_v10/scaling.py':'d5a5db141cd00b4beaa990fe6827599b3248b2fddd87e8dc7809b0dbd9d6633b',
    'zapformer_v10/joiner.py':'e4ed45461997febc1275363420022c6bb6bcf29c45859562fe59c36879f08101',
    'support/v5tok.py':'080d72c31c859b63ae5dccf4d8858cae1d29b5d8cd88ab729c1332eeef5c227e',
    'support/tdt/tdt_loss.py':'c3a4c4665c245e1069d0d3858057b805148061a972955be2175fd19296ee1e1f',
}
BASE = Path('runtime/hf/checkpoints/float32/ko')
SOURCE = Path('runtime/hf/train')
OUT = Path('runtime/reference.safetensors')


def modules():
    for rel, digest in FILES.items():
        path = SOURCE / rel
        if not path.exists():
            url = f'https://huggingface.co/TelegramMessenger/TinyASR/resolve/{REV}/train/{rel}'
            with urllib.request.urlopen(url, timeout=45) as r:
                data = r.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(rel)
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as f:
                f.write(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Invalid reference source {rel}')
    with (BASE/'model.safetensors').open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest() != 'a1f5fc11fbc3a370d5abb2e7c1e827d029091cd56b7a11e9b00385eea2cf8eb4':
            raise ValueError('Invalid reference weights')
    sys.path[:0] = [str(SOURCE / x) for x in ('zapformer_v10','support','support/tdt')]


def run():
    import kaldi_native_fbank as knf
    import numpy as np
    import torch
    from safetensors.torch import load_file, save_file
    from torch import nn
    torch.set_num_threads(2)
    torch.manual_seed(77)
    # The model definitions import these Linux training helpers. The exercised
    # eval path has no k2 calls. Unsupported helpers deliberately fail if used.
    for name in ('k2','encoder_interface','icefall','icefall.utils'):
        sys.modules[name] = types.ModuleType(name)
    sys.modules['encoder_interface'].EncoderInterface = nn.Module
    sys.modules['icefall.utils'].make_pad_mask = None
    sys.modules['icefall.utils'].torch_autocast = None
    os.environ.update(V5_TOK_SIZE='3072',V5_LANGS='ko',V5_OWN_PIECES='ko',
                      V5_BPE_DROPOUT='0',V5_TOK_ALIAS='')
    from decoder import Decoder
    from joiner import Joiner
    from tdt_loss import tdt_loss
    from v5tok import Tokenizer
    from zap_subsampling import Conv2dSubsampling
    from zapformer import Zapformer
    model = nn.Module()
    model.encoder_embed = Conv2dSubsampling(80,256)
    model.encoder = Zapformer(256,downsampling_factor=(1,2,4,2),encoder_dim=(256,384,512,384),
        num_encoder_layers=(3,4,12,4),query_head_dim=48,value_head_dim=64,pos_head_dim=4,
        num_heads=4,feedforward_multiple=(4,4,3,4),conv_params=(31,31,0,31),causal=True,
        chunk_size=(-1,),left_context_frames=(-1,))
    model.lang_embed = nn.Embedding(16,256)
    model.lang_dec = nn.Embedding(16,512)
    model.decoder = Decoder(3104,512,0,6,dec_conv2_k=4)
    model.joiner = Joiner(512,512,512,3104,num_durations=5)
    state = load_file(BASE/'model.safetensors')
    model.load_state_dict({k:v for k,v in state.items() if not k.startswith('simple_')},strict=True)
    del state
    model.eval()

    # Deliberately synthetic signal: no microphone, personal recording or holdout is read.
    pcm = np.random.default_rng(232).normal(0,0.04,160*225).astype('float32')
    opts = knf.FbankOptions()
    opts.frame_opts.dither = 0.
    opts.frame_opts.snip_edges = False
    opts.mel_opts.num_bins = 80
    opts.mel_opts.high_freq = -400
    bank = knf.OnlineFbank(opts)
    bank.accept_waveform(16000,pcm.tolist())
    bank.input_finished()
    feats = torch.from_numpy(np.stack([bank.get_frame(i) for i in range(bank.num_frames_ready)]))
    pieces = Tokenizer(str(BASE/'tokenizer')).encode('오늘은 날씨가 참 좋습니다.','ko')
    labels = torch.tensor([pieces])
    lang = torch.tensor([0])
    y = torch.tensor([[0]+pieces])
    x, lens = model.encoder_embed(feats[None],torch.tensor([len(feats)]))
    x = x + model.lang_embed(lang)[:,None,:]
    mask = torch.arange(x.shape[1])[None,:] >= lens[:,None]
    enc, t_lens = model.encoder(x.transpose(0,1),lens,mask)
    enc = enc.transpose(0,1)
    dec = model.decoder(y) + model.lang_dec(lang)[:,None,:]
    token, dur = model.joiner.forward_tdt(enc[:,:,None,:],dec[:,None,:,:])
    loss = tdt_loss(token, dur, labels, t_lens, torch.tensor([len(pieces)]), 0, list(range(5)), 0.05).sum()
    loss.backward()
    ref = {
        "pcm": torch.from_numpy(pcm),
        "features": feats,
        "labels": labels[0].int(),
        "encoder": enc[0].detach().contiguous(),
        "decoder": dec[0].detach().contiguous(),
        "nll": loss.detach(),
    }
    for key,weight in model.named_parameters():
        if weight.grad is None or not torch.isfinite(weight.grad).all():
            raise ValueError(key)
        ref['grad.'+key] = weight.grad.contiguous()
    print('torch',torch.__version__,'tokens',pieces,'NLL',loss.item(),'gradients',len(ref)-6)
    save_file(ref,str(OUT))

def check_resources():
    vm = subprocess.check_output(["/usr/bin/vm_stat"], text=True)
    page_size = int(re.search(r"page size of (\d+)", vm)[1])
    pages = sum(int(re.search(r"Pages " + k + r":\s*(\d+)", vm)[1])
                for k in ("free", "inactive", "speculative"))
    power = subprocess.check_output(["/usr/bin/pmset", "-g", "batt"], text=True)
    if ("AC Power" not in power.splitlines()[0] or page_size * pages < 3.5 * 2**30
            or shutil.disk_usage(".").free < 40 * 2**30):
        sys.exit("Need AC, 3.5 GiB of available RAM and 40 GiB of free disk space")


def watch(stop):
    # macOS reports ru_maxrss in bytes. All PyTorch work is in this process.
    while not stop.wait(0.1):
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >= 3 * 2**30:
            os._exit(75)


if __name__ == "__main__":
    os.umask(0o077)
    if OUT.exists():
        sys.exit("Reference already present. Preserve it or choose a fresh directory.")
    modules()
    resources = Path.home() / "Library/Application Support/LocalAI/resources"
    resources.mkdir(parents=True, exist_ok=True)
    with (resources / "heavy.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        check_resources()
        if OUT.exists():
            sys.exit("Another job already created the reference")
        stop = threading.Event()
        observer = threading.Thread(target=watch, args=(stop,), daemon=True)
        observer.start()
        try:
            run()
        finally:
            stop.set()
            observer.join()
