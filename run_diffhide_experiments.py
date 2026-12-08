"""DiffHide paper training driver: v3 (Swin), v3_global, trpsteg_v2.
Preserves historical float configuration; use --storage-bits 8 for a separate QAT run.
Requires the existing Li-GAN modules. No GAN or PSF exploration.
"""
import argparse, csv, json, os, random, socket
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import stego_run_two as training_impl
from tensorboardX import SummaryWriter
from torch.optim.lr_scheduler import CosineAnnealingLR
from stego_run_two import load_folders, train_epoch, eval_loop, StegoHistory, plot_stego_training, print_log
from hiding_reveal_v3 import HidingNetV3, RevealNetV3
from trpsteg import TRPStegHide, TRPStegReveal, encrypt, decrypt
SECRET_TYPE = "lensless"
BASE_NAME = "new_hiding_and_revealing_network_global_imagenet"
DATA_DIR = "/scratch/p522p287/DATA/STEN_DATA_LENSLESS/IMAGENET_STEGO_SUBSET/"
OUTPUT_ROOT = "./training"
STORAGE_BITS = None
TRP_NET = dict(dim=96, heads=6, window=8, mlp_ratio=2.0)
TRP_CFG = dict(encrypt=False, double_scramble=True, out_act="linear", patch_norm=True,
               hide_depths=(6,6,6,6), reveal_depths=(6,6,6))
VARIANTS = ("v3", "v3_global", "trpsteg_v2")
V3_HNET_CFG = dict(
    mid_channels=112, patch_size=4, num_groups=4, inner_layers=2,
    win=8, num_heads=8, mlp_ratio=4.0, drop_path=0.02,
    code_ch=8, enc_width=64,
    upsample="bilinear",  # "shuffle" = revision 1 (striped residual)
    write_init="default", # "zero" deadlocked training (no secret info at start)
    output="direct", res_scale=0.38, storage_bits=STORAGE_BITS,
    attn="window",        # "global": every token attends to all 1,024 tokens
    max_step=1, tau=1.0, zero_bias=1.0, rate_target=0.2, rate_weight=0.1,
)
V3_RNET_CFG = dict(
    embed_dim=128, patch_size=4, num_groups=2, inner_layers=4,
    win=8, num_heads=8, mlp_ratio=4.0,
    code_ch=8, dec_width=64, stem_ch=64, estimate_cover=True, res_gain=16.0,
    attn="window",
)

class TRPHideAdapter(nn.Module):
    def __init__(self, trp):
        super().__init__()
        self.encrypt_secret = bool(trp["encrypt"])
        self.double = bool(trp["double_scramble"])
        self.net = TRPStegHide(depths=tuple(trp["hide_depths"]), out_act=trp["out_act"],
                               patch_norm=trp["patch_norm"], **TRP_NET)

    def forward(self, cover_m11, secret_m11):
        c = (cover_m11 + 1) / 2
        s = (secret_m11 + 1) / 2
        if self.encrypt_secret:
            s = encrypt(s, double_scramble=self.double)
        y = self.net(c, s) * 2 - 1
        bits = getattr(self, "storage_bits", None)
        if bits:
            y = y.clamp(-1,1)
            if getattr(self,"hard_forward",True):
                levels = 2**bits-1
                q = ((y+1)*levels/2).round()*2/levels-1
                y = y + (q-y).detach() if self.training else q
        elif not self.training:
            y = y.clamp(-1,1)
        return y

class TRPRevealAdapter(nn.Module):
    def __init__(self, trp):
        super().__init__()
        self.decrypt_secret = bool(trp["encrypt"])
        self.double = bool(trp["double_scramble"])
        self.net = TRPStegReveal(depths=tuple(trp["reveal_depths"]), out_act=trp["out_act"],
                                 patch_norm=trp["patch_norm"], **TRP_NET)

    def forward(self, container_m11):
        s = self.net((container_m11 + 1) / 2)
        if self.decrypt_secret:
            s = decrypt(s, double_scramble=self.double)
        return s * 2 - 1

def build_networks(device, variant, storage_bits=None):
    if variant not in VARIANTS:
        raise ValueError(variant)
    if variant == "trpsteg_v2":
        h, r = TRPHideAdapter(TRP_CFG), TRPRevealAdapter(TRP_CFG)
        h.storage_bits = storage_bits
        h.hard_forward = True
    else:
        attn = "global" if variant == "v3_global" else "window"
        h = HidingNetV3(**{**V3_HNET_CFG, "attn":attn, "storage_bits":storage_bits})
        r = RevealNetV3(**{**V3_RNET_CFG, "attn":attn})
    return h.to(device), r.to(device)


def load_state(net, path):
    state = torch.load(path, map_location="cpu")
    net.load_state_dict({k.removeprefix("module."):v for k,v in state.items()}, strict=True)


def save_atomic(obj, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", choices=["rgb", "full", "noest", "code4", "code16", "noae", "nomatch", "patch8", "lightwrite"], help="rgb = RGB control; all other choices = lensless Global experiments")
    p.add_argument("--data", default=DATA_DIR)
    p.add_argument("--name", default="diffhide_controlled")
    p.add_argument("--epochs", type=int, default=None, help="Default 100 DiffHide / 200 TRPSteg")
    p.add_argument("--bs", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--beta", type=float, default=.7)
    p.add_argument("--storage-bits", type=int, choices=[0,8], default=0)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--test-only", "--test_only", action="store_true")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    args.variant = ["v3_global"]
    args.secret_mode = "rgb" if args.experiment == "rgb" else "lensless"
    args.ablation = "full" if args.experiment == "rgb" else args.experiment
    return args


def build_experiment_networks(device, variant, bits, ablation):
    if ablation == "full":
        return build_networks(device, variant, bits)
    if variant == "trpsteg_v2":
        raise ValueError("Ablations apply only to DiffHide")
    attn = "global" if variant == "v3_global" else "window"
    hc = {**V3_HNET_CFG, "attn": attn, "storage_bits": bits}
    rc = {**V3_RNET_CFG, "attn": attn}
    if ablation == "noest": rc["estimate_cover"] = False
    if ablation in ("code4", "code16"):
        hc["code_ch"] = rc["code_ch"] = int(ablation[4:])
    if ablation == "patch8": hc["patch_size"] = rc["patch_size"] = 8
    h, r = HidingNetV3(**hc), RevealNetV3(**rc)
    if ablation == "lightwrite":
        width = hc["mid_channels"]
        h.write = nn.Sequential(nn.Conv2d(2*width,32,1), nn.GELU(),
            nn.Conv2d(32,32,3,padding=1), nn.GELU(), nn.Conv2d(32,3,3,padding=1))
    return h.to(device), r.to(device)


def run_one(args, variant, device):
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    epochs = args.epochs if args.epochs is not None else (200 if variant == "trpsteg_v2" else 100)
    if epochs < 1 or args.bs < 1 or args.warmup < 0: raise ValueError("Invalid training settings")
    bits = args.storage_bits or None
    name = f"{args.name}__{args.secret_mode}__{variant}__{args.ablation}" + ("__qat8" if bits else "")
    training_impl.CODE_AE_WEIGHT = 0.0 if args.ablation == "noae" else 1.0
    training_impl.CODE_MATCH_WEIGHT = 0.0 if args.ablation == "nomatch" else 1.0
    root = Path(OUTPUT_ROOT)/name
    ck = root/"checkPoints"; logs = root/"trainingLogs"; pics = root/"output"/"int_output"
    if args.test_only:
        if not (ck/"netH.pth").is_file() or not (ck/"netR.pth").is_file(): raise FileNotFoundError(f"Missing checkpoint pair: {ck}")
        logs = root/"test_only"/"trainingLogs"; pics = root/"test_only"/"images"
    if not args.test_only and (root/"DONE").exists():
        print(f"[skip] completed: {root}"); return
    if not args.test_only and not args.resume and root.exists():
        raise FileExistsError(f"Existing checkpoint: {root}; use --resume or another --name")
    for p in (ck,logs,pics): p.mkdir(parents=True,exist_ok=True)
    config = dict(variant=variant, secret_mode=args.secret_mode, ablation=args.ablation, data=str(Path(args.data).resolve()), epochs=epochs, batch_size=args.bs,
                  beta=args.beta, lr=args.lr, storage_bits=bits, warmup=args.warmup, seed=args.seed,
                  optimizer="adam" if variant=="trpsteg_v2" else "adamw", schedule="cosine")
    state_path=ck/"last_training_state.pth"
    if args.resume and not args.test_only:
        if not state_path.exists(): raise FileNotFoundError(state_path)
        if json.loads((root/"config.json").read_text()) != config: raise ValueError("Resume settings differ from saved config")
    elif not args.test_only:
        (root/"config.json").write_text(json.dumps(config, indent=2))
    H,R=build_experiment_networks(device,variant,bits,args.ablation)
    if args.test_only:
        saved=json.loads((root/"config.json").read_text())
        if saved != config: raise ValueError("Test settings differ from saved config")
        load_state(H,ck/"netH.pth"); load_state(R,ck/"netR.pth")
    loaders=load_folders(args.data,args.bs,args.workers,secret_mode=args.secret_mode)
    opt=argparse.Namespace(niter=epochs,gan_niter=0,batchSize=args.bs,lr=args.lr,beta=args.beta,
        ngpu=1,debug=args.debug,dataset=name,outPics=str(pics),outckpts=str(ck),outlogs=str(logs),
        remark=name,hostname=socket.gethostname(),test="test" if args.test_only else "",
        workers=args.workers,freq_loss=None,freq_weight=None,freq_active=False)
    log=str(logs/"training.log")
    writer=SummaryWriter(log_dir=str((root/"test_only" if args.test_only else root)/"tensorboard"))
    history=StegoHistory()
    try:
        if not args.test_only:
            def make_opt(m):
                if variant=="trpsteg_v2": return torch.optim.Adam(m.parameters(),lr=args.lr)
                return torch.optim.AdamW(m.parameters(),lr=args.lr,betas=(.9,.99),weight_decay=1e-4)
            oh,orr=make_opt(H),make_opt(R)
            sh,sr=CosineAnnealingLR(oh,T_max=epochs),CosineAnnealingLR(orr,T_max=epochs)
            start=0
            if args.resume:
                st=torch.load(state_path,map_location="cpu",weights_only=False)
                H.load_state_dict(st["H"]); R.load_state_dict(st["R"])
                oh.load_state_dict(st["oh"]); orr.load_state_dict(st["orr"])
                sh.load_state_dict(st["sh"]); sr.load_state_dict(st["sr"])
                history=st["history"]; start=st["epoch"]+1
                random.setstate(st["python_rng"]); np.random.set_state(st["numpy_rng"])
                torch.set_rng_state(st["torch_rng"])
                if torch.cuda.is_available() and st["cuda_rng"] is not None: torch.cuda.set_rng_state_all(st["cuda_rng"])
            print_log(json.dumps(config),log,debug=args.debug)
            print_log(f"Parameters: H={sum(p.numel() for p in H.parameters()):,}, R={sum(p.numel() for p in R.parameters()):,}",log,debug=args.debug)
            for e in range(start,epochs):
                H.hard_forward=e>=args.warmup
                if hasattr(H,"step_scale"): H.step_scale=1.0
                th,tr,tt=train_epoch(e,loaders[:2],H,R,opt,device,log,writer,oh,orr,cut_off_epoch=epochs)
                history.append_train(th,tr,tt)
                # Always validate using the selected storage precision, even during warm-up.
                H.hard_forward=True
                val=eval_loop("val",loaders[2:4],H,R,opt,device,log,writer,str(pics),e)
                history.append_val(**val)
                sh.step(); sr.step()
                save_atomic(H.state_dict(),ck/"netH.pth"); save_atomic(R.state_dict(),ck/"netR.pth")
                save_atomic(dict(epoch=e,H=H.state_dict(),R=R.state_dict(),oh=oh.state_dict(),orr=orr.state_dict(),
                    sh=sh.state_dict(),sr=sr.state_dict(),history=history,python_rng=random.getstate(),
                    numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),state_path)
                row=dict(epoch=e+1,train_H=th,train_R=tr,train_weighted=th+args.beta*tr,**val)
                with (root/"metrics.csv").open("a" if e else "w",newline="") as f:
                    w=csv.DictWriter(f,fieldnames=list(row));
                    if e==0: w.writeheader()
                    w.writerow(row)
                if (e+1)%10==0 or e+1==epochs: plot_stego_training(history,str(root))
        H.hard_forward=True
        test=eval_loop("test",loaders[4:6],H,R,opt,device,log,writer,str(pics),0)
        ((root/"test_only" if args.test_only else root)/"test_metrics.json").write_text(json.dumps(test,indent=2))
        if not args.test_only: (root/"DONE").write_text(name+"\n")
    finally: writer.close()


def main():
    args=parse_args(); device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    for variant in args.variant:
        run_one(args,variant,device)
        if torch.cuda.is_available(): torch.cuda.empty_cache()

if __name__=="__main__": main()
