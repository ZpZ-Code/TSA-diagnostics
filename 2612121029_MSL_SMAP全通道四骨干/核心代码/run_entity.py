"""One benchmark job = (dataset entity, backbone, seed).

Trains the backbone with CANDI's official trainer (or loads it), scores train/val/test once without TTA,
then, for each alpha, runs the one official TTA setting (see OFFICIAL) with CANDI's adapters (M2N2 and CANDI),
following Predictor.predict() of CANDI@28c9679 step by step (score a batch, then adapt on it).

Only the data loading is ours (Parquet copies of the original releases in Data/03_Public);
model, trainer, thresholder and adapters are imported unchanged from the CANDI repo copy.

Usage: python run_entity.py --ds SMD --entity machine-1-8 --backbone MLP --seed 0
"""
import argparse, os, sys, json, time, shutil
from copy import deepcopy

BENCH = '/data/datasets/zpz/warehouse/TSA/benchmark'
CANDI = f'{BENCH}/code/CANDI'
sys.path.insert(0, f'{BENCH}/code/pylib')
sys.path.insert(0, CANDI)
os.chdir(CANDI)

import numpy as np
import pandas as pd
import torch

from config import get_cfg_defaults
import datasets.build as DB
import datasets.loader as DL
from datasets.build import TSDataset
from datasets.util import downsample
from models.build import build_model
from trainer import build_trainer, prepare_inputs
from predictor import Predictor
from threshold import Thresholder
from tta.adapter import construct_adapter
from utils.misc import set_seeds
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc

DATA = '/data/datasets/zpz/warehouse/TSA/data/03_Public'
RES = os.environ.get('BENCH_RES', '/data/datasets/zpz/warehouse/TSA/results')  # override only for checks
ALPHAS = (0.5, 1.0, 5.0)
# 2026-11-12 tuned-baseline runs: BENCH_TUNED = json {backbone: {method: overrides}} (one setting for every entity
# and alpha, selected by run_grid.py / grid_table.py); results go to BENCH_OUT, backbones / no-TTA are read from RES.
OUT = os.environ.get('BENCH_OUT', RES)
TUNED = json.load(open(os.environ['BENCH_TUNED'])) if os.environ.get('BENCH_TUNED') else None


def tuned_tag(method, o):
    """Same strings as run_grid.tag_of."""
    if method == 'M2N2':
        return f"lr{o['lr']}" if o.get('gamma', 0.99999) == 0.99999 else f"lr{o['lr']}_gm{o['gamma']}"
    if method == 'CANDI':
        return f"lr{o['lr']}_st{o['steps']}_g{o['gate']}"
    return f"lr{o['lr']}_g{o['gate']}_st{o['steps']}"


def tuned_settings(bb):
    out = []
    for mth in ('M2N2', 'CANDI'):
        o = dict(TUNED[bb][mth])
        if mth == 'M2N2':
            o.setdefault('steps', 1); o.setdefault('gate', 0.0)
        out.append((mth, tuned_tag(mth, o), o))
    return out
NVAR = {'SMD': 38, 'PSM': 25, 'SWaT': 51, 'MSL': 55, 'SMAP': 25, 'GECCO': 9, 'PUMP': 44,   # GECCO, PUMP added 2026-11-19
        'CATS4': 17, 'CATS3': 17, 'CATS5': 17}   # 2026-11-25: CATS3/CATS5 dev extension (CATSv2 id 3/5, recurring anomalies). 2026-11-21: development-set drift tuning series (TSB-AD-M CATSv2 id 4), not in result tables
# 2026-11-25 confirmation sets (R30): EXA<id> / GHL<id>, loaded like GECCO; channel counts from data/03_Public/confirm_meta.csv
CONFIRM = {}
try:
    import pandas as _pd
    _d = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../data/03_Public')   # 2026-11-26: + confirm2_meta.csv (R35)
    _cm = _pd.concat([_pd.read_csv(f'{_d}/{f}') for f in ('confirm_meta.csv', 'confirm2_meta.csv', 'devdrift_meta.csv') if os.path.isfile(f'{_d}/{f}')])
    CONFIRM = dict(zip(_cm.ds, _cm.nvar.astype(int)))
except Exception:
    pass
NVAR.update(CONFIRM)

# 2026-11-15 field sets with per-channel labels (one npz per series: X (T, C), labels (T, C) in {1, 0, -1}).
# Protocol (user, 2026-11-15): first half of the series = train (then the usual 80/20 train/val split), second
# half = test; training and thresholds never look at labels. The time-level label used by the existing code
# paths (adapter diagnostics, legacy window metrics) is "any channel anomalous"; the reported evaluation is per
# channel (summarize_perch.py) from the per-channel window errors saved as *_ch.npy.
# 2026-11-21: env BENCH_PERCH points at another directory in the same format (private field sets v3.2:
# data/07_FieldV3/perch_s<k>, built by prep_field_v3.py; injection seed k must go with --seed k). Unset = 06_PerChannel.
PERCH_DIR = os.environ.get('BENCH_PERCH', '/data/datasets/zpz/warehouse/TSA/data/06_PerChannel')
PERCH = json.load(open(f'{PERCH_DIR}/meta.json')) if os.path.isfile(f'{PERCH_DIR}/meta.json') else {}
NVAR.update({k: v['n_var'] for k, v in PERCH.items()})


class ChanCap:
    """Collects per-channel window errors (B, C) = mean over time of every unreduced 3-D F.mse_loss computed
    inside the `with` block (the models' get_anomaly_scores and TAFAS's score each compute exactly one).
    Re-enterable; results accumulate."""
    def __init__(self):
        self.out = []

    def __enter__(self):
        import torch.nn.functional as F_
        self._F, self._orig = F_, F_.mse_loss

        def wrapped(inp, tgt, *a, **k):
            r = self._orig(inp, tgt, *a, **k)
            if k.get('reduction') == 'none' and r.dim() == 3:
                self.out.append(r.mean(1).detach().cpu())
            return r
        F_.mse_loss = wrapped
        return self

    def __exit__(self, *exc):
        self._F.mse_loss = self._orig
        return False

    def array(self):
        return torch.cat(self.out).numpy().astype(np.float32)


def save_ch(path, cap, agg):
    """Save per-channel errors; they must average (over channels) to the aggregated scores."""
    ch = cap.array() if isinstance(cap, ChanCap) else np.asarray(cap, dtype=np.float32)
    assert ch.shape[0] == len(agg), (ch.shape, len(agg))
    fin = np.isfinite(agg)
    if fin.any():
        d = np.abs(ch[fin].mean(1) - agg[fin]) / (np.abs(agg[fin]) + 1e-12)
        assert np.nanmax(d) < 1e-3, f'per-channel errors do not average to the score (max rel diff {np.nanmax(d):.3g})'
    np.save(path, ch)

# 2026-11-10 user decision: no grid search. One official setting per dataset and alpha.
# (lr, steps, gating init) from CANDI's scripts/<dataset>/<dataset>_alpha_<a>.sh;
# datasets without a script use SMD 1-7's setting (lr 0.001, 1 step, gate 0.5).
OFFICIAL = {
    ('SMD', 'machine-1-7'): {0.5: (0.001, 1, 0.5), 1.0: (0.001, 1, 0.5), 5.0: (0.001, 1, 0.5)},
    ('SMD', 'machine-1-8'): {0.5: (0.1, 1, 0.5), 1.0: (0.1, 1, 0.5), 5.0: (0.03, 1, 0.5)},
    ('SMD', 'machine-2-1'): {0.5: (0.01, 5, 0.5), 1.0: (0.03, 5, 0.5), 5.0: (0.1, 5, 0.5)},
    ('SMD', 'machine-2-4'): {0.5: (0.01, 5, 0.5), 1.0: (0.01, 5, 0.5), 5.0: (0.1, 5, 0.0)},
    ('SMD', 'machine-3-2'): {0.5: (0.03, 1, 0.1), 1.0: (0.03, 1, 0.1), 5.0: (0.03, 1, 0.0)},
    ('SWaT', 'SWaT'): {0.5: (0.1, 5, 0.5), 1.0: (0.1, 5, 0.5), 5.0: (0.03, 5, 0.5)},
}
DEFAULT = (0.001, 1, 0.5)


def settings(ds, entity, alpha):
    """[(method, tag, overrides)] for one dataset entity and alpha. In CANDI's code M2N2 shares the TTA solver
    settings of the script (same learning rate) and always takes 1 step (construct_adapter forces it)."""
    lr, st, g = OFFICIAL.get((ds, entity), {}).get(alpha, DEFAULT)
    return [('M2N2', f'lr{lr}', dict(lr=lr, steps=1, gate=0.0)),
            ('CANDI', f'lr{lr}_st{st}_g{g}', dict(lr=lr, steps=st, gate=g))]


# ---------------- data ----------------
_CACHE = {}


def _part(ds, part):
    d = pd.read_parquet(f'{DATA}/{ds}/{part}/data.parquet')
    y = pd.read_parquet(f'{DATA}/{ds}/{part}/labels.parquet')['label'].to_numpy().astype(int)
    return d.iloc[:, 1:].to_numpy(np.float64), y


def load_raw(ds, entity):
    key = (ds, entity)
    if key in _CACHE:
        return _CACHE[key]
    if ds == 'SMD':                       # OmniAnomaly pkl files (CANDI's input) are float32
        tr, _ = _part(ds, f'{entity}_train'); te, y = _part(ds, f'{entity}_test')
        tr, te = tr.astype(np.float32), te.astype(np.float32)
    elif ds in ('PSM', 'SWaT', 'GECCO', 'PUMP', 'CATS4', 'CATS3', 'CATS5') or ds in CONFIRM:   # CATS4 added 2026-11-21 (loaded like GECCO)
        tr, _ = _part(ds, 'train'); te, y = _part(ds, 'test')
        if ds == 'PSM':                   # PSM train has NaNs; Anomaly-Transformer's PSM loader uses nan_to_num
            tr, te = np.nan_to_num(tr), np.nan_to_num(te)
        tr, te = tr.astype(np.float32), te.astype(np.float32)   # CANDI's SWaT loader casts to float32
    elif ds in ('MSL', 'SMAP') and entity != ds:   # 2026-12-11: one telemanom channel as its own entity (M2N2's protocol, e.g. MSL P-15, SMAP T-3)
        tr, _ = _part(ds, f'{entity}_train'); te, y = _part(ds, f'{entity}_test')
        tr, te = tr.astype(np.float32), te.astype(np.float32)
    elif ds in ('MSL', 'SMAP'):           # entity == ds: concatenate channels in sorted chan_id order (OmniAnomaly convention)
        chans = sorted(p[:-6] for p in os.listdir(f'{DATA}/{ds}') if p.endswith('_train'))
        trs, tes, ys = [], [], []
        for c in chans:
            a, _ = _part(ds, f'{c}_train'); b, yy = _part(ds, f'{c}_test')
            trs.append(a); tes.append(b); ys.append(yy)
        tr, te, y = np.concatenate(trs).astype(np.float32), np.concatenate(tes).astype(np.float32), np.concatenate(ys)
    elif ds in PERCH:
        z = np.load(f'{PERCH_DIR}/{ds}.npz')
        X, lab = z['X'].astype(np.float32), z['labels']
        h = len(X) // 2
        tr, te, y = X[:h], X[h:], (lab[h:] == 1).any(1).astype(int)
    else:
        raise ValueError(ds)
    _CACHE[key] = (tr, te, y)
    return _CACHE[key]


class ParquetSegLoader(TSDataset):
    """Same split / downsample / scaling order as CANDI's SMD and SWaT loaders."""
    def _load_data(self):
        ds, entity = self.cfg.DATA.NAME.split('|')
        if ds in PERCH and 'seed' in PERCH[ds]:   # v3 per-seed data (2026-11-21): injection seed must equal the run's seed
            assert PERCH[ds]['seed'] == self.cfg.SEED, (ds, PERCH_DIR, PERCH[ds]['seed'], self.cfg.SEED)
        train, test, test_labels = load_raw(ds, entity)
        train_labels = np.zeros(train.shape[0])
        train, val, train_labels, val_labels = self._split_train_val(train, train_labels)
        if self.downsample_rate > 1:      # CANDI: SWaT is median-downsampled by 5 after the split
            r = self.downsample_rate
            train, val, test = downsample(train, r), downsample(val, r), downsample(test, r)
            train_labels, val_labels, test_labels = downsample(train_labels, r), downsample(val_labels, r), downsample(test_labels, r)
        return train, val, test, train_labels, val_labels, test_labels


def _build_dataset(cfg, split):
    return ParquetSegLoader(cfg, split)


DB.build_dataset = _build_dataset
DL.build_dataset = _build_dataset


# ---------------- config ----------------
def make_cfg(ds, entity, backbone, seed, ckdir, tmpdir):
    cfg = get_cfg_defaults()
    cfg.DATA.NAME = f'{ds}|{entity}'
    cfg.DATA.N_VAR = NVAR[ds]
    cfg.DATA.DOWNSAMPLE_RATE = 5 if ds == 'SWaT' else 1   # utils/parser.py: SWaT -> DOWNSAMPLE_RATE 5
    cfg.MODEL.NAME = backbone
    cfg.SEED = seed
    cfg.TIMESNET.enc_in = cfg.DATA.N_VAR
    cfg.TIMESNET.c_out = cfg.DATA.N_VAR
    cfg.TRAIN.CHECKPOINT_DIR = ckdir
    cfg.RESULT_DIR = tmpdir      # CANDIAdapter dumps val_representations.npy here; overwritten each run
    cfg.VISIBLE_DEVICES = ''     # GPU chosen by CUDA_VISIBLE_DEVICES from the queue
    return cfg


def patch_timesnet_memory(m):
    """TimesNet + CANDI on the large datasets does not fit a 16 GB GPU in CANDI's code (2026-11-10, SMAP OOM):
    (1) CANDIAdapter.__init__ embeds the whole validation set in one forward pass. We keep that whenever it fits;
        only on OOM it is redone in chunks of 256 windows (the validation loader's batch size). TimesNet picks
        its FFT periods per batch, so the chunked result differs slightly; runs that needed it are flagged.
    (2) The test-time Mahalanobis distances form a (batch x references x 512) tensor (~7 GB per copy on SMAP).
        They are computed in row chunks of 32 test windows: each row is the same arithmetic, so this is exact.
    Applied to TimesNet only; the MLP runs used CANDI's code unchanged."""
    import tta.candi.adapter_candi as AC
    info = {'val_repr_chunked': False}
    orig = m.get_representations

    def get_repr(x):
        if x.shape[0] <= 256:
            return orig(x)
        try:
            return orig(x)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            info['val_repr_chunked'] = True
            return torch.cat([orig(x[i:i + 256]) for i in range(0, x.shape[0], 256)])
    m.get_representations = get_repr
    return info


def _any_close(rep, refs, cov_inv, thr, chunk=32):
    """(Mahalanobis^2(rep_i, ref_j) < thr).any(over j), row-chunked; same expression as CANDI's code per row."""
    out = []
    for i in range(0, rep.shape[0], chunk):
        r = rep[i:i + chunk]
        d = r.unsqueeze(1) - refs.unsqueeze(0)
        out.append((torch.sum(d @ cov_inv * d, dim=-1) < thr).any(dim=1))
    return torch.cat(out) if out else torch.zeros(0, dtype=torch.bool, device=rep.device)


@torch.no_grad()
def chunked_get_samples_to_adapt(self, x, scores):
    """Copy of CANDIAdapter.get_samples_to_adapt (CANDI@28c9679, USE_FPM branch) with the two Mahalanobis
    masks computed by _any_close. Bound to TimesNet+CANDI adapters only."""
    from scipy.stats import chi2
    cfgc = self.cfg.TEST.TTA.CANDI
    assert cfgc.USE_FPM and cfgc.USE_HARD and cfgc.USE_MODERATE
    representations = self.model.get_representations(x)
    latent_dim = representations.shape[1]
    # hard
    mask_hard_sim = _any_close(representations, self.topk_representations, self.representations_cov_inv,
                               chi2.ppf(0.05, df=latent_dim))
    mask_hard = mask_hard_sim & (scores > self.thresholder.threshold)
    selected_x_hard = x[mask_hard]
    if len(selected_x_hard) > 0:
        offset = self.iter * len(scores)
        idx = (mask_hard.nonzero(as_tuple=True)[0] + offset).tolist()
        self.n_samples_to_adapt_hard += len(selected_x_hard)
        self.samples_to_adapt_hard.append(selected_x_hard)
        self.total_samples_to_adapt_hard += len(selected_x_hard)
        self.total_anomalies_in_hard += (self.test_labels[idx] == 1).sum().item()
    # moderate (CANDI's code overwrites the Q1-Q3 score mask with `scores < threshold`; kept as is)
    mask_moderate_score = scores < self.thresholder.threshold
    mask_moderate_sim = _any_close(representations, self.moderate_representations, self.representations_cov_inv,
                                   chi2.ppf(0.05, df=latent_dim))
    mask_moderate = mask_moderate_score & mask_moderate_sim
    selected_x_moderate = x[mask_moderate]
    if len(selected_x_moderate) > 0:
        offset = self.iter * len(scores)
        idx = (mask_moderate.nonzero(as_tuple=True)[0] + offset).tolist()
        self.n_samples_to_adapt_moderate += len(selected_x_moderate)
        self.samples_to_adapt_moderate.append(selected_x_moderate)
        self.total_samples_to_adapt_moderate += len(selected_x_moderate)
        self.total_anomalies_in_moderate += (self.test_labels[idx] == 1).sum().item()
    self.iter += 1


def window_metrics(scores, labels, pred):
    if not np.isfinite(scores).all():   # adaptation diverged (e.g. lr 0.1, 5 steps): keep the run, mark it
        return dict(AUROC=float('nan'), AUPRC=float('nan'), Precision=float('nan'), Recall=float('nan'), F1=float('nan'),
                    diverged=True, n_nonfinite=int((~np.isfinite(scores)).sum()))
    out = {'AUROC': float(roc_auc_score(labels, scores))}
    p, r, _ = precision_recall_curve(labels, scores)
    out['AUPRC'] = float(auc(r, p))
    tp = np.sum(pred & (labels == 1)); fp = np.sum(pred & (labels == 0)); fn = np.sum(~pred & (labels == 1))
    P = tp / (tp + fp + 1e-12); R = tp / (tp + fn + 1e-12)
    out.update(Precision=float(P), Recall=float(R), F1=float(2 * P * R / (P + R + 1e-12)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ds', required=True); ap.add_argument('--entity', default=None)
    ap.add_argument('--backbone', required=True); ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--only', default=None, help='comma list of method:tag to run (timing tests)')
    ap.add_argument('--no_tta', action='store_true')
    a = ap.parse_args()
    ds, bb, seed = a.ds, a.backbone, a.seed
    entity = a.entity or ds
    tail = f'{ds}/{bb}/seed{seed}/{entity}'
    ckdir = f'{RES}/_backbones/{tail}'
    tmpdir = f'{BENCH}/tmp/{ds}_{bb}_seed{seed}_{entity}'
    os.makedirs(ckdir, exist_ok=True); os.makedirs(tmpdir, exist_ok=True)
    cfg = make_cfg(ds, entity, bb, seed, ckdir, tmpdir)
    t0 = time.time()

    # 1) backbone: official trainer (main.py order: seeds -> build model -> trainer -> train -> load best)
    set_seeds(seed)
    model = build_model(cfg)
    trainer = build_trainer(cfg, model)
    # The trainer saves checkpoint_best.pth during training, so only TRAIN_DONE marks a finished backbone;
    # an interrupted run (checkpoint but no marker) is retrained from scratch.
    if not os.path.isfile(f'{ckdir}/TRAIN_DONE'):
        if os.path.isfile(f'{ckdir}/checkpoint_best.pth'):
            os.remove(f'{ckdir}/checkpoint_best.pth')
        with open(f'{ckdir}/config.txt', 'w') as f:
            f.write(cfg.dump())
        trainer.cfg.RESULT_DIR = ckdir   # best_result.txt next to the checkpoint
        trainer.train()
        open(f'{ckdir}/TRAIN_DONE', 'w').write(f'{time.time() - t0:.0f}s\n')
        print(f'[time] train {time.time() - t0:.0f}s', flush=True)
    model = trainer.load_best_model()
    del trainer

    # 2) scores without TTA, computed once (identical to Predictor.predict before the TTA loop)
    t1 = time.time()
    pred = Predictor(cfg, model, tta=True)
    base = pred.model
    with torch.no_grad():
        base.eval()
        train_scores = pred._get_train_scores()
        cap_v, cap_t = ChanCap(), ChanCap()
        with cap_v:
            val_scores, val_inputs = pred._get_val_scores(return_inputs=True)
        with cap_t:
            test_scores = pred._get_test_scores()
        test_labels = pred._get_test_labels()
    point_labels = np.asarray(pred.test_loader.dataset.test_labels).astype(int)
    notta = f'{RES}/NoTTA/{tail}'
    os.makedirs(notta, exist_ok=True)
    np.save(f'{notta}/test_scores.npy', test_scores.astype(np.float32))
    np.save(f'{notta}/test_labels.npy', test_labels.astype(np.int8))
    np.save(f'{notta}/point_labels.npy', point_labels.astype(np.int8))
    np.save(f'{notta}/val_scores.npy', val_scores.astype(np.float32))
    np.save(f'{notta}/train_scores.npy', train_scores.astype(np.float32))
    if ds in PERCH:
        save_ch(f'{notta}/val_scores_ch.npy', cap_v, val_scores); save_ch(f'{notta}/test_scores_ch.npy', cap_t, test_scores)
    thr = {}
    for al in ALPHAS:
        c = cfg.clone(); c.TEST.THRESHOLD.ANOMALY_RATIO = al
        thr[al] = float(Thresholder(c, None, None, train_scores, val_scores).threshold)
    wm = {str(al): window_metrics(test_scores, test_labels, test_scores > thr[al]) for al in ALPHAS}
    json.dump(dict(thresholds={str(k): v for k, v in thr.items()}, window=wm, n_test_windows=int(len(test_scores)),
                   n_points=int(len(point_labels)), seconds=time.time() - t1), open(f'{notta}/result.json', 'w'), indent=1)
    print(f'[time] base scoring {time.time() - t1:.0f}s  AUPRC={wm["5.0"]["AUPRC"]:.4f}', flush=True)
    if a.no_tta:
        return

    # 3) TTA grid; each run starts from a fresh copy of the trained backbone
    only = set(a.only.split(',')) if a.only else None
    for al in ALPHAS:
        for method, tag, o in (tuned_settings(bb) if TUNED else settings(ds, entity, al)):
            if only and f'{method}:{tag}' not in only:
                continue
            out = f'{OUT}/{method}/{tail}/alpha{al}/{tag}'
            if os.path.isfile(f'{out}/result.json'):
                continue
            t2 = time.time()
            c = cfg.clone()
            c.TEST.THRESHOLD.ANOMALY_RATIO = al
            c.TEST.TTA.METHOD = method
            c.TEST.TTA.SOLVER.BASE_LR = o['lr']
            c.TEST.TTA.STEPS = o['steps']
            c.TEST.TTA.CANDI.GATING_INIT = o['gate']
            if 'gamma' in o:
                c.TEST.TTA.M2N2.GAMMA = o['gamma']
            set_seeds(seed)
            m = deepcopy(base)
            chunk_info = {}
            with torch.no_grad():
                m.eval()
                th = Thresholder(c, None, None, train_scores, val_scores)
                if (bb == 'TIMESNET' or (ds in ('GECCO', 'PUMP', 'CATS4', 'CATS3', 'CATS5') or ds in CONFIRM)) and method == 'CANDI':   # 2026-11-19: also MLP on the new sets (exact, memory only); CATS4 2026-11-21
                    chunk_info = patch_timesnet_memory(m)
                adapter = construct_adapter(c, m, th, test_labels=test_labels, val_scores=val_scores,
                                            val_inputs=val_inputs if method == 'CANDI' else None)
                if (bb == 'TIMESNET' or (ds in ('GECCO', 'PUMP', 'CATS4', 'CATS3', 'CATS5') or ds in CONFIRM)) and method == 'CANDI':   # 2026-11-19: also MLP on the new sets (exact, memory only); CATS4 2026-11-21
                    import types
                    adapter.get_samples_to_adapt = types.MethodType(chunked_get_samples_to_adapt, adapter)
                s_all, p_all = [], []
                cap = ChanCap()
                for inputs in pred.test_loader:
                    inputs, _ = prepare_inputs(inputs)
                    with cap:
                        s = m.get_anomaly_scores(inputs)
                    s_all.append(s); p_all.append(s > adapter.thresholder.threshold)
                    adapter.adapt(inputs, s)
                s_all = torch.concat(s_all).cpu().numpy(); p_all = torch.concat(p_all).cpu().numpy()
            os.makedirs(out, exist_ok=True)
            np.save(f'{out}/test_scores_w_tta.npy', s_all.astype(np.float32))
            if ds in PERCH:
                save_ch(f'{out}/test_scores_ch_w_tta.npy', cap, s_all)
            res = dict(method=method, tag=tag, alpha=al, **o, threshold=float(th.threshold),
                       window=window_metrics(s_all, test_labels, p_all), n_adapt=int(adapter.n_adapt),
                       seconds=time.time() - t2, **chunk_info)
            if method == 'CANDI':
                res.update(adapt_hard=int(adapter.total_samples_to_adapt_hard), adapt_moderate=int(adapter.total_samples_to_adapt_moderate),
                           ano_in_hard=int(adapter.total_anomalies_in_hard), ano_in_moderate=int(adapter.total_anomalies_in_moderate))
            json.dump(res, open(f'{out}/result.json.tmp', 'w'), indent=1)
            os.replace(f'{out}/result.json.tmp', f'{out}/result.json')
            print(f'[time] {method} a{al} {tag} {res["seconds"]:.0f}s AUPRC={res["window"]["AUPRC"]:.4f}', flush=True)
            del m, adapter
            torch.cuda.empty_cache()
    shutil.rmtree(tmpdir, ignore_errors=True)
    print(f'[done] total {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
