# Author : Pramil Paudel
# This project is an effective demonstration of covet communication with effective utilization of the lensless imaging system
import os, re, time, socket, argparse, multiprocessing as mp
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tensorboardX import SummaryWriter
import matplotlib
from image_combiner import embed_lsb_2bits_batch
from stego.HidingNetworkUpdated import SwinHidingNet6Ch
from stego.custom_loss import CombinedLoss, RevealLoss, loss_R_collapse_resistant, loss_R_simple
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR, ReduceLROnPlateau

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stego.SwinReveal import RevealNet as RevealNet
from stego.Stego_Utlis import compute_metrics
import lensless.lenslessConverter as lenslessConverter
import utils.transformed as transforms

# ============================ Args (only used ones) ============================ #
parser = argparse.ArgumentParser()
parser.add_argument('--dataset', default="test")
parser.add_argument('--workers', type=int, default=0)
parser.add_argument('--batchSize', type=int, default=2)
parser.add_argument('--niter', type=int, default=100)
parser.add_argument('--lr', type=float, default=1e-4)
parser.add_argument('--beta1', type=float, default=0.9)
parser.add_argument('--ngpu', type=int, default=1)
parser.add_argument('--outPics', default='./training/')
parser.add_argument('--outckpts', default='./training/')
parser.add_argument('--outlogs', default='./training/')
parser.add_argument('--remark', default='test')
parser.add_argument('--test', default='')  # '' = train+test, 'test' = test-only with pretrained
parser.add_argument('--hostname', default=socket.gethostname())
parser.add_argument('--debug', type=bool, default=False)
parser.add_argument('--beta', type=float, default=0.20)

# ============================ Constants / Settings ============================ #
processing_image_size = (128, 128)
secret_scene_processing_size = (64, 64)
cut_off_epoch = 100  # switch to GAN stage after this many epochs
retrain = False  # load pretrained H/R if True or if --test == 'test'


# ============================ Small Utils ============================ #
class Avg:
    def __init__(self): self.reset()

    def reset(self): self.sum = 0.0; self.cnt = 0

    @property
    def avg(self): return self.sum / max(self.cnt, 1)

    def update(self, v, n=1): self.sum += float(v) * n; self.cnt += n


def make_dirs(*paths):
    for p in paths: os.makedirs(p, exist_ok=True)


def print_log(msg, path=None, console=True, debug=False):
    if console: print(msg)
    if debug or not path: return
    make_dirs(os.path.dirname(path))
    with open(path, 'a+', encoding='utf-8') as f:
        f.write(msg + '\n')


def get_device_and_root():
    if torch.cuda.is_available():
        return torch.device("cuda:0"), "/scratch/p522p287/DATA/STEN_DATA/DIV2K_STEN/", 4
    return torch.device("cpu"), "C://Users/p522p287/Documents/PhDCS/data/", 4
    # return torch.device("cpu"), "/Users/patthar/Documents/Projects/DATA/steg_data/", 4
    # return torch.device("cpu"), "/home/p522p287/Documents/data/steg_data/", 4


def tfms():
    return transforms.Compose([transforms.Resize(size=processing_image_size), transforms.ToTensor()])


# ============================ Load Data ============================ #
def load_folders(root, bs, workers):
    def folder(p): return datasets.ImageFolder(p, tfms())

    mkdl = lambda p, sh, dl: DataLoader(folder(p), batch_size=bs, num_workers=workers,
                                        pin_memory=True, shuffle=sh, drop_last=dl)
    train_cover = mkdl(os.path.join(root, 'train_cover'), True, True)
    train_secret = mkdl(os.path.join(root, 'train_secret'), True, True)
    val_cover = mkdl(os.path.join(root, 'validation_cover'), False, False)
    val_secret = mkdl(os.path.join(root, 'validation_secret'), False, False)
    test_cover = mkdl(os.path.join(root, 'test_cover'), False, False)
    test_secret = mkdl(os.path.join(root, 'test_secret'), False, False)
    return train_cover, train_secret, val_cover, val_secret, test_cover, test_secret


def weights_init(m):
    n = m.__class__.__name__
    if 'Conv' in n and hasattr(m, 'weight') and m.weight is not None:
        nn.init.normal_(m.weight, 0.0, 0.02)
    if 'BatchNorm' in n and hasattr(m, 'weight') and m.weight is not None:
        nn.init.normal_(m.weight, 1.0, 0.02)
        if hasattr(m, 'bias') and m.bias is not None: nn.init.zeros_(m.bias)


def to_grid_img(t):
    t = t.detach().cpu()
    if t.ndim == 4 and t.size(1) in (1, 3): t = t[0]
    if t.ndim == 3 and t.size(0) in (1, 3): t = t.permute(1, 2, 0)
    a = t.numpy()
    a = (a - a.min()) / (a.max() - a.min() + 1e-8)
    return np.clip(a, 0, 1)


def plot_grid_triplet(cover, int_cont, cont, secret_lensless, rec_secret, partial_rec, save_path, metrics=None, n=6):
    titles = ["Cover", "Int_Container", "Container", "Secret", "Recovered Secret", "Partial Reconstruction",
              "Diff(Cont-Cov)"]
    stacks = [cover, int_cont, cont, secret_lensless, rec_secret, partial_rec, cont - cover]
    r = len(stacks)
    n = min(n, cover.size(0))
    fig, axes = plt.subplots(r, n, figsize=(4 * n, 3 * r), dpi=100)
    for i in range(r):
        for j in range(n):
            axes[i, j].axis("off")
            img = to_grid_img(stacks[i][j])
            axes[i, j].imshow(img)
            if i == 0: axes[i, j].set_title(f"#{j + 1}", fontsize=11)
        axes[i, 0].annotate(titles[i], xy=(0, 0.5), xytext=(-35, 0), xycoords='axes fraction',
                            textcoords='offset points', ha='right', va='center', fontsize=10, fontweight='bold')
    if metrics:
        for j in range(min(n, len(metrics))):
            psnr, ssim, mse = float(metrics[j]["PSNR"]), float(metrics[j]["SSIM"]), float(metrics[j]["MSE"])
            axes[-1, j].text(0.5, -0.25, f"PSNR {psnr:.2f}\nSSIM {ssim:.3f}\nMSE {mse:.5f}",
                             ha='center', va='top', fontsize=9, transform=axes[-1, j].transAxes)
    make_dirs(os.path.dirname(save_path));
    plt.savefig(save_path, bbox_inches='tight');
    plt.close(fig)


def safe_partial_reconstruct(converter, x):
    if x.dim() == 3: x = x.unsqueeze(0)  # force (1,C,H,W)
    return converter.partial_reconstruct_tensor_rev_updated(x)


# ============================ Core Forward ============================ #
def forward_h_r(Hnet, Rnet, covers, secrets, device, stage_train=True):
    # Resize secret to 64 and convert to lensless domain
    secrets_64 = F.interpolate(secrets, size=secret_scene_processing_size, mode='bilinear', align_corners=False)
    lensless = lenslessConverter.convert_into_lensless(secrets_64).to(covers.device)
    # Hiding: concat cover + lensless secret
    x_lsb = embed_lsb_2bits_batch(covers, secrets_64)
    # container = Hnet(x_lsb if stage_train else x_lsb.detach())
    container = Hnet(covers, secrets_64)
    # Cover fidelity (CombinedLoss)
    loss_H = CombinedLoss(factors=(0.9, 0.05, 0.05)).to(device)(container, covers)
    # Reveal secret
    rev_secret = Rnet(container)

    rev_partial = safe_partial_reconstruct(lenslessConverter, rev_secret).to(device)
    # Secret fidelity (center-focused)
    # loss_R = RevealLoss(factors=(0.7, 0.2, 0.1)).to(device)(lensless, rev_secret)
    loss_R = loss_R_simple(rev_secret, lensless, container, w_neg=0.2)
    return container, x_lsb, loss_H, rev_secret, rev_partial, loss_R, lensless


# ============================ Steganographic Train Loops ============================ #
def train_epoch(epoch, loaders, Hnet, Rnet, opt, device, logPath, writer,
                g_pack, optimizerH, optimizerR):
    train_cover, train_secret = loaders
    Hnet.train() if epoch < cut_off_epoch else Hnet.eval()
    Rnet.train() if epoch < cut_off_epoch else Rnet.eval()
    if hasattr(Rnet, 'use_center_weight'): Rnet.use_center_weight = epoch < cut_off_epoch

    Hm, Rm, Sm = Avg(), Avg(), Avg()
    # model_G, model_D, opt_G, opt_D, scheduler_G, scheduler_D, losses, iter_losses = g_pack

    for i, (cb, sb) in enumerate(zip(train_cover, train_secret)):
        covers = (cb[0] if isinstance(cb, (list, tuple)) else cb).to(device)
        secrets = (sb[0] if isinstance(sb, (list, tuple)) else sb).to(device)

        if epoch < cut_off_epoch:  # Stage 1: train H & R jointly
            Hnet.zero_grad(set_to_none=True)
            Rnet.zero_grad(set_to_none=True)
            container, int_cont, loss_H, rev_secret, rev_partial, loss_R, lensless = forward_h_r(
                Hnet, Rnet, covers, secrets, device, True
            )
            Hm.update(loss_H.item(), covers.size(0))
            Rm.update(loss_R.item(), covers.size(0))
            # total = loss_H + opt.beta * (loss_R / (Rm.avg + 1e-6))  # normalized R-term
            total = loss_H + opt.beta * loss_R
            total.backward()
            optimizerH.step()
            optimizerR.step()
            Sm.update((loss_H.item() + loss_R.item()), covers.size(0))

            def grad_sum(m):
                s = 0.0
                for p in m.parameters():
                    if p.grad is not None:
                        s += p.grad.abs().sum().item()
                return s

            print('H grad sum:', grad_sum(Hnet))
            print('R grad sum:', grad_sum(Rnet))

            # quick qualitative dump every 5 epochs on first batch
            if epoch % 1 == 0 and i == 0:
                with torch.no_grad():
                    met = compute_metrics(torch.clamp(covers, 0, 1), torch.clamp(container.detach(), 0, 1))
                plot_grid_triplet(
                    cover=covers, int_cont=int_cont, cont=container.detach(), secret_lensless=lensless,
                    rec_secret=rev_secret, partial_rec=rev_partial,
                    save_path=f"{opt.outPics}/train_epoch_{epoch}_{i}.png",
                    metrics=met, n=min(5, covers.size(0))
                )
        # else:  # Stage 2: GAN polish (H/R fixed for fwd only)
        #     with torch.no_grad():
        #         container, _, rev_secret, rev_partial, _, _ = forward_h_r(Hnet, Rnet, covers, secrets, device, False)
        #     model_G, model_D, G_loss, D_loss = G_trainer.generator_network_train(
        #         model_G, model_D, opt_G, opt_D, scheduler_G, scheduler_D,
        #         covers.float(), container.float(), rev_secret.float(), rev_partial.float(),
        #         secrets.float(), epoch, i, device, opt.outPics
        #     )

    msg = f"[Epoch {epoch}] H: {Hm.avg:.4f} | R: {Rm.avg:.4f} | Sum: {Sm.avg:.4f}"
    print_log(msg, logPath, debug=opt.debug)
    writer.add_scalar('train/H_loss_avg', Hm.avg, epoch)
    writer.add_scalar('train/R_loss_avg', Rm.avg, epoch)
    writer.add_scalar('train/sum_loss_avg', Sm.avg, epoch)


# ============================ Evaluation Loop ============================ #
def eval_loop(kind, loaders, Hnet, Rnet, opt, device, logPath, writer,
              g_pack, out_dir, epoch):
    cover_loader, secret_loader = loaders
    Hnet.eval();
    Rnet.eval()
    if hasattr(Rnet, 'use_center_weight'): Rnet.use_center_weight = True

    Hm, Rm = Avg(), Avg()
    # model_G, model_D = g_pack[0], g_pack[1]

    with torch.no_grad():
        for i, (cb, sb) in enumerate(zip(cover_loader, secret_loader)):
            covers = (cb[0] if isinstance(cb, (list, tuple)) else cb).to(device)
            secrets = (sb[0] if isinstance(sb, (list, tuple)) else sb).to(device)
            container, int_cont, loss_H, rev_secret, rev_partial, loss_R, _ = forward_h_r(
                Hnet, Rnet, covers, secrets, device, False
            )
            Hm.update(loss_H.item(), covers.size(0))
            Rm.update(loss_R.item(), covers.size(0))
            #
            # G_tester.test_step(
            #     model_G=model_G, model_D=model_D,
            #     cover_images=covers.float(), container_images=container.float(),
            #     secret_input=rev_partial.float(), gt_secret=secrets.float(),
            #     batch=i, batch_size=covers.size(0), RESULTS_DIR=out_dir,
            #     device=device, epoch=epoch, isValidation=(kind == 'val')
            # )

    norm_R = Rm.avg / (Rm.avg + 1e-6) * Hm.avg
    total = Hm.avg + opt.beta * norm_R
    msg = (f"{kind.title()} Epoch {epoch}: H={Hm.avg:.6f} R={Rm.avg:.6f} "
           f"NormR={norm_R:.6f} Total={total:.6f}")
    print_log(msg, logPath, debug=opt.debug)
    writer.add_scalar(f'{kind}/H_loss_avg', Hm.avg, epoch)
    writer.add_scalar(f'{kind}/R_loss_avg', Rm.avg, epoch)
    writer.add_scalar(f'{kind}/sum_loss_avg', total, epoch)
    return total, Rm.avg


# ============================ Main ============================ #
if __name__ == '__main__':
    opt = parser.parse_args()

    device, DATA_BASE_FOLDER, default_bs = get_device_and_root()
    opt.batchSize = default_bs  # keep your original device-based batch sizing

    # Pretrained dirs (same as your originals)
    TRAINED_MODEL_DIRECTORY_FOR_TESTING = "/scratch/p522p287/CODE/LiGANS/training/g020_May_27_2025_01-10-27_AM_test/"
    TRAINED_MODEL_DIRECTORY_FOR_GAN = "/scratch/p522p287/CODE/LiGANS/training/g020_May_19_2025_05-20-02_PM_/"

    # Experiment naming
    cur_time = time.strftime('%b_%d_%Y_%I-%M-%S_%p', time.localtime())
    safe = lambda s: re.sub(r'[<>:"/\\|?*, ]', '_', s)
    exp = f"{safe(opt.hostname)}_{safe(cur_time)}_{safe(opt.remark)}"

    # Paths
    out_ckpt = os.path.join(opt.outckpts, exp, "checkPoints")
    out_logs = os.path.join(opt.outlogs, exp, "trainingLogs")
    out_pics = os.path.join(opt.outPics, exp, "output")
    make_dirs(out_ckpt, out_logs, out_pics)
    logPath = os.path.join(out_logs, f'{opt.dataset}_{opt.batchSize}_log.txt')
    writer = SummaryWriter(log_dir=os.path.join("runs", exp))

    # Data
    n_workers = min(opt.workers, mp.cpu_count())
    (train_cover_loader, train_secret_loader,
     val_cover_loader, val_secret_loader,
     test_cover_loader, test_secret_loader) = load_folders(DATA_BASE_FOLDER, opt.batchSize, n_workers)

    # Models
    # Hnet = SwinHidingNet(in_channels=3, mid_channels=96, out_channels=3, patch_size=2, num_blocks=10).to(device)
    # Hnet = SwinHidingNet6Ch(mid_channels=96, out_channels=3, patch_size=2, num_blocks=10).to(device)

    Hnet = SwinHidingNet6Ch(
        mid_channels=80,
        out_channels=3,
        patch_size=4,
        num_groups=2,
        inner_layers=2,
        win=4,
        num_heads=4,
        mlp_ratio=4.0,
        drop=0.05,
        attn_drop=0.15,
        drop_path=0.2,
        use_film=False,
        pad=0
    ).to(device)

    # Hnet = SwinHidingNetTwoInput(
    #     mid=96,  # good default
    #     patch_size=2,  # keep 2 for 128→64 tokens
    #     num_blocks=6,  # depth — 6 or 8 is good
    #     max_residual=0.05  # keep distortion small (0.03–0.08)
    # ).to(device)
    Rnet = RevealNet(embed_dim=96, depth=6, num_heads=6, window_size=8).to(device)
    # Rnet = RevealNet().to(device)

    if retrain or opt.test == 'test':
        Hnet.load_state_dict(torch.load(os.path.join(TRAINED_MODEL_DIRECTORY_FOR_TESTING, "checkPoints", "netH.pth"),
                                        map_location='cpu'))
        Rnet.load_state_dict(torch.load(os.path.join(TRAINED_MODEL_DIRECTORY_FOR_TESTING, "checkPoints", "netR.pth"),
                                        map_location='cpu'))
    else:
        Hnet.apply(weights_init)
        Rnet.apply(weights_init)

    if opt.ngpu > 1:
        Hnet = nn.DataParallel(Hnet).to(device)
        Rnet = nn.DataParallel(Rnet).to(device)

    # GAN pack (unchanged behaviour)
    # model_G, model_D, opt_G, opt_D, scheduler_G, scheduler_D, losses, iter_losses, last_epoch = G_utils.load_models(
    #     netG='unet128', netD='basic', chkpoint=0, learning_rate=1e-4, device=device,
    #     test_mode="skipping", len_data=len(train_cover_loader),
    #     batch_size=opt.batchSize, ngpu=1,
    #     test_directory=os.path.join(TRAINED_MODEL_DIRECTORY_FOR_GAN, "checkPoints/")
    # )
    # Temporary
    last_epoch = 0
    # g_pack = (model_G, model_D, opt_G, opt_D, scheduler_G, scheduler_D, losses, iter_losses)
    g_pack = None

    # Optims & schedulers
    opt_H = torch.optim.AdamW(Hnet.parameters(), lr=1e-4, betas=(0.9, 0.99), weight_decay=1e-4)
    opt_R = torch.optim.AdamW(Rnet.parameters(), lr=1e-4, betas=(0.9, 0.99), weight_decay=1e-4)
    schedulerH = ReduceLROnPlateau(opt_H, mode='min', factor=0.2, patience=5, verbose=True)
    schedulerR = ReduceLROnPlateau(opt_R, mode='min', factor=0.2, patience=5, verbose=True)

    print_log(str(opt), logPath, debug=opt.debug)
    best_val = float('inf')

    # Train / Val or Test-only
    if opt.test == '':
        for epoch in range(last_epoch, opt.niter + last_epoch):
            train_epoch(
                epoch,
                loaders=(train_cover_loader, train_secret_loader),
                Hnet=Hnet, Rnet=Rnet, opt=opt, device=device,
                logPath=logPath, writer=writer, g_pack=g_pack,
                optimizerH=opt_H, optimizerR=opt_R
            )
            val_total, val_R = eval_loop(
                'val',
                loaders=(val_cover_loader, val_secret_loader),
                Hnet=Hnet, Rnet=Rnet, opt=opt, device=device,
                logPath=logPath, writer=writer, g_pack=g_pack,
                out_dir=TRAINED_MODEL_DIRECTORY_FOR_TESTING, epoch=epoch
            )
            schedulerH.step(val_total);
            schedulerR.step(val_R)
            torch.save(Hnet.state_dict(), os.path.join(out_ckpt, "netH.pth"))
            torch.save(Rnet.state_dict(), os.path.join(out_ckpt, "netR.pth"))
    # Final test
    eval_loop(
        'test',
        loaders=(test_cover_loader, test_secret_loader),
        Hnet=Hnet, Rnet=Rnet, opt=opt, device=device,
        logPath=logPath, writer=writer, g_pack=g_pack,
        out_dir=TRAINED_MODEL_DIRECTORY_FOR_TESTING, epoch=0
    )
    writer.close()
    print("completed !!")
