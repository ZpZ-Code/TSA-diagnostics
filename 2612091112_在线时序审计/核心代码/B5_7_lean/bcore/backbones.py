"""冻结骨干（与各基线共用同一份预训练权重）。

骨干是把窗口批 (B, L, C) 映射为重构 (B, L, C) 的 nn.Module，并带属性 tail：
- MLP、TimesNet（CANDI 的实现）：输入窗 10，tail = 0，误差取整窗平均；
- PatchTST、iTransformer（Time-Series-Library，逐窗口归一化）：输入窗 100，tail = 10，误差只取最后 10 个位置。
"""
import os
import sys

import torch
import torch.nn as nn

TP = '/data/datasets/zpz/warehouse/TSA/baselines/_shared/third_party'
TSL_CODE = '/data/datasets/zpz/warehouse/TSA/benchmark/code'
for p in (os.path.join(TP, 'pylib'), os.path.join(TP, 'CANDI_backbone')):
    if p not in sys.path:
        sys.path.insert(0, p)
ROOT = os.environ.get('BCODE_BACKBONES', '/data/datasets/zpz/warehouse/TSA/results/_backbones')
INPUT_WIN = {'MLP': 10, 'TIMESNET': 10, 'PATCHTST': 100, 'ITRANSFORMER': 100}


def _ckdir(ds, name, seed, entity):
    d = f'{ROOT}/{ds}/{name}/seed{seed}/{entity}'
    if not os.path.isfile(f'{d}/TRAIN_DONE'):
        raise FileNotFoundError(d)
    return d


def _candi(name, ds, entity, seed, n_var, win):
    from config import get_cfg_defaults
    from models.mlp.modeling_mlp import MLP
    from models.timesnet.modeling_timesnet import TimesNet
    cfg = get_cfg_defaults()
    cfg.DATA.N_VAR, cfg.DATA.WIN_SIZE, cfg.MODEL.NAME = n_var, win, name
    cfg.TIMESNET.enc_in = cfg.TIMESNET.c_out = n_var
    cfg.TEST.TTA.ENABLE = False
    model = {'MLP': MLP, 'TIMESNET': TimesNet}[name](cfg)
    ck = torch.load(f'{_ckdir(ds, name, seed, entity)}/checkpoint_best.pth', map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model_state'], strict=True)
    model.tail = 0
    return model


def _tslib(name, ds, entity, seed, n_var, win):
    if TSL_CODE not in sys.path:
        sys.path.insert(0, TSL_CODE)
    import tslib_bb as TB

    class TSLBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.core = TB.make_model(name, n_var)
            self.tail = win

        def forward(self, x):
            return self.core(x, None, None, None)

    m = TSLBackbone()
    m.core.load_state_dict(torch.load(f'{_ckdir(ds, name, seed, entity)}/checkpoint_best.pth', map_location='cpu'))
    return m


def build_backbone(name, ds, entity, seed, n_var, win, device):
    """冻结、eval 模式的骨干"""
    build = _candi if name in ('MLP', 'TIMESNET') else _tslib
    model = build(name, ds, entity, seed, n_var, win).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
