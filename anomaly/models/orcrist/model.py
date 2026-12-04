"""Orcrist: one conditional VAE for all the services of an app, the service being its condition.

Versions are named by two letters: the macro area first (A = metrics; B, C, ... will add traces and logs), then the
version inside it. A version never changes once its results are written: a new idea is a new version, and a new
component is a switch, off in the versions before it.

A sample is one service at one 30 s step: x, its B0 features from inputs.prepare (restarts stays a rule of the
protocol). Each feature is standardized over all services together, so the level of a service is carried by its
condition instead of being removed by the scaling. The decoder gives a mean and a deviation per feature, the deviation
at least SIGMA_MIN in log1p units: a cell almost flat in training (threads 33 vs 34 of an idle mongo) cannot make the
score explode. A cell flat or mostly missing in training is left out, as in the PCA.

A version with traces reads inputs.TRACE after the metrics, in the same encoder and decoder. The call graph is not in the
network: it was used to compute those features (anomaly/typed.py, time_features).

Score of a feature: its squared residual in decoder deviations, ((x - mu) / sigma)^2, with z at the encoder's mean, so
the score is deterministic and is a sum over features like the PCA's SPE. spread() also gives the deviation (for the
normal range) and the KL of the step's posterior from the prior: the "state" signal, high when the service is where
training never saw it, even with features that agree with each other.

Ensemble is the mean of networks that differ only in the seed: its score is the mean of theirs, so it does not depend on
one initialisation.

It trains on the GPU when there is one (DEVICE), with deterministic algorithms: the same seed on the same device gives
the same model. CPU and GPU do not give the same numbers, so every result to compare comes from one device, written in
the parameters (DEVICE).
"""
import copy
import math
import os
import time
import warnings

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS: set before CUDA starts
import torch  # noqa: E402
from torch import nn
from torch.nn import functional as F

from anomaly import inputs
from anomaly.models.orcrist.versions import VERSIONS

TYPES = ("service", "mongodb", "memcached", "redis")  # the technology, read from the name; the rest are app services
D, H, K = 4, 32, 4  # embedding size, hidden units per layer, latent size
LAYERS = 2  # hidden layers of the encoder and of the decoder
SIGMA_MIN = 0.1  # floor of the decoder deviation, in log1p units (the z floor of the feature analysis)
INSTANCE_DROPOUT = 0.2  # type+instance: the instance embedding is dropped with this probability in training
BETA = 1.0  # weight of the KL in the loss once the warm-up is over (1: the ELBO); early stopping uses it too
DROPOUT = 0.0  # of the hidden units of the encoder and of the decoder
NORM = "none"  # after each hidden linear layer: "none", "layer" or "batch"
BATCH, LR, WEIGHT_DECAY = 512, 1e-3, 0.0  # AdamW: the weight decay apart from the gradient; with 0 it is Adam
MAX_EPOCHS, PATIENCE, KL_WARMUP = 300, 20, 20  # epochs; the KL weight grows linearly to BETA over KL_WARMUP epochs
MIN_FINITE, MIN_SD = 0.95, 1e-6  # a cell enters as in the PCA: finite in this share of training, not flat
SEED, THREADS = 0, int(os.environ.get("OMP_NUM_THREADS", 8))  # cv.launch sets it (fewer during a collection)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # where the network trains and scores
# The defaults of every parameter; Orcrist(version, **hp) overrides them (the training notebook tunes them)
HP = {"D": D, "H": H, "K": K, "LAYERS": LAYERS, "SIGMA_MIN": SIGMA_MIN, "INSTANCE_DROPOUT": INSTANCE_DROPOUT,
      "BETA": BETA, "DROPOUT": DROPOUT, "NORM": NORM, "BATCH": BATCH, "LR": LR, "WEIGHT_DECAY": WEIGHT_DECAY, "MAX_EPOCHS": MAX_EPOCHS,
      "PATIENCE": PATIENCE, "KL_WARMUP": KL_WARMUP, "MIN_FINITE": MIN_FINITE, "MIN_SD": MIN_SD, "SEED": SEED,
      "DEVICE": DEVICE}


def service_type(name):
    return next((t for t in TYPES[1:] if t in name), TYPES[0])


def mlp(i, o, h, layers, dropout=0.0, norm="none"):
    dims, hidden = [i] + [h] * layers, []
    for a, b in zip(dims, dims[1:]):
        hidden += [nn.Linear(a, b), *{"none": [], "layer": [nn.LayerNorm(b)], "batch": [nn.BatchNorm1d(b)]}[norm], nn.ReLU()]
        hidden += [nn.Dropout(dropout)] if dropout else []
    return nn.Sequential(*hidden, nn.Linear(dims[-1], o))


class Net(nn.Module):
    def __init__(self, types, n_features, condition, prior, sigma_min, hp, clip=False):
        super().__init__()
        self.kind, self.prior_kind, self.dropout = condition, prior, hp["INSTANCE_DROPOUT"]
        D, H, K, L = hp["D"], hp["H"], hp["K"], hp["LAYERS"]
        self.register_buffer("types", torch.as_tensor(types))
        self.register_buffer("sigma_min", torch.as_tensor(sigma_min, dtype=torch.float32))
        if condition == "onehot":
            self.register_buffer("onehot", torch.eye(len(types)))
            d = len(types)
        else:
            self.instance = nn.Embedding(len(types), D)
            if condition == "type+instance":
                self.tech = nn.Embedding(len(TYPES), D)
            d = D
        more = H, L, hp["DROPOUT"], hp["NORM"]
        self.enc, self.dec = mlp(n_features + d, 2 * K, *more), mlp(K + d, 2 * n_features, *more)
        if prior == "service":
            self.prior = nn.Linear(d, 2 * K)
        self.clip = clip
        if clip:  # [2, S, F], the lowest and highest standardized value of each cell in training: fit fills it
            self.register_buffer("seen", torch.zeros(2, len(types), n_features))

    def condition(self, s):
        if self.kind == "onehot":
            return self.onehot[s]
        e = self.instance(s)
        if self.kind == "type+instance":
            if self.training:
                e = e * (torch.rand(len(s), 1, device=s.device) >= self.dropout)
            e = e + self.tech(self.types[s])
        return e

    def forward(self, x, s):
        """(mean, deviation) of x, the KL per latent dimension and the posterior mean of z; z is sampled in training,
        the mean otherwise."""
        e = self.condition(s)
        xe = torch.maximum(torch.minimum(x, self.seen[1][s]), self.seen[0][s]) if self.clip else x
        mq, lq = self.enc(torch.cat([xe, e], 1)).chunk(2, 1)
        mp, lp = self.prior(e).chunk(2, 1) if self.prior_kind == "service" else (torch.zeros_like(mq), torch.zeros_like(lq))
        lq, lp = lq.clamp(-8, 8), lp.clamp(-8, 8)  # log-variances
        z = mq + torch.randn_like(mq) * (0.5 * lq).exp() if self.training else mq
        mx, sx = self.dec(torch.cat([z, e], 1)).chunk(2, 1)
        kl = 0.5 * (lp - lq + (lq.exp() + (mq - mp) ** 2) / lp.exp() - 1)
        return mx, self.sigma_min + F.softplus(sx), kl, mq


def loss(net, x, m, s, beta):
    """Gaussian negative log-likelihood of the cells in the model, plus beta times the KL; mean over samples.
    -> (loss, its NLL, its KL per latent dimension), the last two detached, to follow the training."""
    mx, sx, kl, _ = net(x, s)
    nll, k = (m * (sx.log() + 0.5 * ((x - mx) / sx) ** 2)).sum(1), kl.sum(1)
    return (nll + beta * k).mean(), nll.detach().mean(), kl.detach().mean(0)


class Orcrist:
    features = tuple(f for f in inputs.B0 if f != "restarts")  # the metrics; a version with traces adds its own
    on_epoch = None  # called with each epoch's row of history during fit: the training notebook watches it live

    def __init__(self, version, **hp):
        if set(hp) - set(HP):
            raise ValueError(f"unknown Orcrist parameters {sorted(set(hp) - set(HP))}, known: {list(HP)}")
        self.version = version
        self.params = {"version": version, **VERSIONS[version], **HP, **hp}
        if VERSIONS[version].get("traces"):
            self.features = self.features + inputs.TRACE

    def _samples(self, A, drop_empty=False):
        """[T, S, F] -> (x, cells in the model and finite, service) of the T*S samples, x standardized, 0 where not.
        drop_empty leaves out the samples with no such cell (training)."""
        Z = (A - self.mu) / self.sd
        m = self.cols[None] & np.isfinite(Z)
        T, S, Fn = A.shape
        t = lambda a: torch.as_tensor(a.reshape(T * S, Fn), dtype=torch.float32)
        x, m, s = t(np.where(m, Z, 0)), t(m), torch.arange(S).repeat(T)
        keep = m.any(1) if drop_empty else slice(None)
        return x[keep], m[keep], s[keep]

    def fit(self, X, val, services):
        """X, val: lists of [T, S, len(features)] arrays from inputs.prepare, healthy loaded steps; val stops training.
        self.history: one row per epoch (the KL weight, the training loss with its NLL and KL as trained, the val
        loss with its NLL and KL, the active latent dimensions on val, the seconds so far)."""
        p = self.params
        torch.manual_seed(p["SEED"])  # CPU and CUDA generators
        torch.set_num_threads(THREADS)
        torch.use_deterministic_algorithms(True)
        dev = torch.device(p["DEVICE"])
        rng = np.random.default_rng(p["SEED"])
        A = np.concatenate(X)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN cells: features a service does not have
            self.mu, sd = np.nanmean(A, (0, 1)), np.nanstd(A, (0, 1))
            flat = (np.nan_to_num(np.nanstd(A, 0)) <= p["MIN_SD"]) & ~np.isin(self.features, inputs.FLAT_OK)
            self.cols = (np.isfinite(A).mean(0) >= p["MIN_FINITE"]) & ~flat
        self.sd = np.where(sd > p["MIN_SD"], sd, 1.0)
        trace = np.isin(self.features, inputs.TRACE)
        self.sd[trace] = np.maximum(np.nan_to_num(sd[trace]), inputs.TRACE_SD_MIN)
        self.net = Net([TYPES.index(service_type(s)) for s in services], len(self.features), p["condition"], p["prior"],
                       p["SIGMA_MIN"] / self.sd, p, p.get("clip", False)).to(dev)
        tx, tm, ts = (a.to(dev) for a in self._samples(A, drop_empty=True))
        if self.net.clip:
            for i in range(len(services)):  # tx is 0 where a cell is missing: 0 is the mean, the value a missing one takes
                if (ts == i).any():
                    self.net.seen[0, i], self.net.seen[1, i] = tx[ts == i].amin(0), tx[ts == i].amax(0)
        vx, vm, vs = (a.to(dev) for a in self._samples(np.concatenate(val), drop_empty=True))
        opt = torch.optim.AdamW(self.net.parameters(), lr=p["LR"], weight_decay=p["WEIGHT_DECAY"])
        best, self.history, start = (math.inf, 0, None), [], time.time()
        for epoch in range(p["MAX_EPOCHS"]):
            self.net.train()
            beta = min(1.0, (epoch + 1) / max(p["KL_WARMUP"], 1)) * p["BETA"]
            run = torch.zeros(3, dtype=torch.float64, device=dev)  # summed on the device: no sync per batch
            for i in np.array_split(rng.permutation(len(tx)), math.ceil(len(tx) / p["BATCH"])):
                i = torch.as_tensor(i, device=dev)
                opt.zero_grad()
                total, nll, kl = loss(self.net, tx[i], tm[i], ts[i], beta)
                total.backward()
                opt.step()
                run += len(i) * torch.stack([total.detach(), nll, kl.sum()]).double()
            run = run.cpu().numpy()
            self.net.eval()
            with torch.no_grad():
                total, nll, kl = loss(self.net, vx, vm, vs, p["BETA"])
                v = float(total)
            row = {"epoch": epoch + 1, "beta": beta, **dict(zip(("train_loss", "train_nll", "train_kl"), run / len(tx))),
                   "val_loss": v, "val_nll": float(nll), "val_kl": float(kl.sum()),
                   "active_dims": int((kl > 0.01).sum()), "seconds": round(time.time() - start, 2)}
            self.history.append(row)
            if self.on_epoch:
                self.on_epoch(row)
            if v < best[0]:
                best = (v, epoch, copy.deepcopy(self.net.state_dict()))
            elif epoch - best[1] >= p["PATIENCE"] and epoch >= p["KL_WARMUP"]:
                break
        if best[2] is None:
            raise FloatingPointError(f"the val loss was never finite: {self.params}")
        history = [h["val_loss"] for h in self.history]
        self.net.load_state_dict(best[2])
        self.net.eval()
        with torch.no_grad():
            _, sx, kl, _ = self.net(tx, ts)
            train_loss = float(loss(self.net, tx, tm, ts, p["BETA"])[0])
        sx, kl, ts = sx.cpu(), kl.cpu(), ts.cpu()
        S = len(services)
        self.sigma = np.array([(sx[ts == i] * torch.as_tensor(self.sd, dtype=torch.float32)).mean(0).numpy() for i in range(S)])
        self.kl_dims = np.array([kl[ts == i].mean(0).numpy() for i in range(S)])
        self.params.update(epochs=len(history), best_epoch=best[1] + 1, val_loss=round(best[0], 4),
                           train_loss=round(train_loss, 4), seconds=round(time.time() - start, 1),
                           parameters=sum(w.numel() for w in self.net.parameters()),
                           active_dims=int((kl.mean(0) > 0.01).sum()), val_curve=[round(h, 4) for h in history])
        return self

    def _forward(self, X):
        """(x, m, mean, deviation) [T, S, F] and (KL per dimension, posterior mean) [T, S, K] of one run."""
        x, m, s = self._samples(X)
        dev = next(self.net.parameters()).device
        with torch.no_grad():
            mx, sx, kl, mq = (a.cpu() for a in self.net(x.to(dev), s.to(dev)))
        T, S, Fn = X.shape
        K = self.params["K"]
        return (x.numpy().reshape(T, S, Fn), m.numpy().reshape(T, S, Fn).astype(bool), mx.numpy().reshape(T, S, Fn),
                sx.numpy().reshape(T, S, Fn), kl.numpy().reshape(T, S, K), mq.numpy().reshape(T, S, K))

    def score(self, X):
        """One run [T, S, F] -> (r2, expected), both [T, S, F]: each feature's squared residual in decoder deviations,
        0 where the cell is out of the model or missing (a missing value counts as expected), and the decoder's mean in
        prepare units, NaN out of the model."""
        x, m, mx, sx, _, _ = self._forward(X)
        r2 = np.where(m, ((x - mx) / sx) ** 2, 0.0)
        return r2, np.where(self.cols[None], mx * self.sd + self.mu, np.nan)

    def spread(self, X):
        """One run [T, S, F] -> (sd [T, S, F], the decoder deviation in prepare units, NaN out of the model;
        kl [T, S], the KL of each step's posterior from the prior)."""
        _, _, _, sx, kl, _ = self._forward(X)
        return np.where(self.cols[None], sx * self.sd, np.nan), kl.sum(2)

    def latent(self, X):
        """One run [T, S, F] -> (z, kl), both [T, S, K]: the posterior mean of the latent state and its KL from the
        prior per dimension. For the notebooks: what the latent state encodes."""
        _, _, _, _, kl, mq = self._forward(X)
        return mq, kl

    def saved(self):
        """What save writes of one network."""
        t = lambda a: torch.as_tensor(np.asarray(a))
        return {"state": self.net.state_dict(), "params": self.params, "mu": t(self.mu), "sd": t(self.sd),
                "cols": t(self.cols), "sigma": t(self.sigma), "kl_dims": t(self.kl_dims)}

    def save(self, path, services, thresholds=None):
        """Everything scoring needs, in one file: the weights, the scaling, the cells in the model, the parameters,
        the services in their order and, from anomaly/models/train.py, the threshold of each."""
        save(path, [self], services, thresholds)

    @classmethod
    def restored(cls, f):
        """The network of saved(), on the device it trained on when there is one."""
        p = f["params"]
        m = cls(p["version"], **{k: v for k, v in p.items() if k in HP})
        m.params = p
        m.mu, m.sd, m.cols, m.sigma, m.kl_dims = (f[k].numpy() for k in ("mu", "sd", "cols", "sigma", "kl_dims"))
        st = f["state"]
        m.net = Net(st["types"].tolist(), len(m.features), p["condition"], p["prior"], st["sigma_min"].numpy(), p, p.get("clip", False))
        m.net.load_state_dict(st)
        m.net.to(p["DEVICE"] if p["DEVICE"] == "cpu" or torch.cuda.is_available() else "cpu").eval()
        return m

    def card(self, services):
        """What the model learned, per service: its type, columns left out, condition vector, mean deviation per
        feature (prepare units) and mean KL per latent dimension on training."""
        dev = next(self.net.parameters()).device
        e = None if self.net.kind == "onehot" else self.net.condition(torch.arange(len(services), device=dev)).detach().cpu().numpy()
        return {s: {"type": service_type(s), "columns": int(self.cols[i].sum()),
                    "left_out": [f for f, c in zip(self.features, self.cols[i]) if not c],
                    "condition": None if e is None else [round(float(v), 3) for v in e[i]],
                    "sigma": {f: round(float(v), 4) for f, v, c in zip(self.features, self.sigma[i], self.cols[i]) if c},
                    "kl_per_dim": [round(float(v), 3) for v in self.kl_dims[i]]}
                for i, s in enumerate(services)}


class Ensemble:
    """Orcrist trained once per seed of SEEDS, the rest equal: the score of a feature is the mean of the networks'
    squared residuals, the expected value the mean of theirs, its deviation that of the mixture of their predictions."""
    on_epoch = None

    def __init__(self, version, SEEDS, **hp):
        self.nets = [Orcrist(version, **hp | {"SEED": s}) for s in SEEDS]
        self.version, self.features = version, self.nets[0].features
        self.params = {k: v for k, v in self.nets[0].params.items() if k != "SEED"} | {"SEEDS": list(SEEDS)}

    def fit(self, X, val, services):
        for m in self.nets:
            m.on_epoch = self.on_epoch
            m.fit(X, val, services)
        self._summary()
        return self

    def _summary(self):
        """How the networks trained, in params: the mean of each number, the networks' own values stay in nets."""
        for k in ("epochs", "best_epoch", "val_loss", "train_loss", "active_dims"):
            self.params[k] = round(float(np.mean([m.params[k] for m in self.nets])), 4)
        self.params.update(seconds=round(sum(m.params["seconds"] for m in self.nets), 1),
                           parameters=sum(m.params["parameters"] for m in self.nets))

    def score(self, X):
        r2, expected = zip(*(m.score(X) for m in self.nets))
        return np.mean(r2, 0), np.mean(expected, 0)

    def spread(self, X):
        sd, kl = zip(*(m.spread(X) for m in self.nets))
        return np.sqrt(np.mean(np.square(sd), 0) + np.var([m.score(X)[1] for m in self.nets], 0)), np.mean(kl, 0)

    def save(self, path, services, thresholds=None):
        save(path, self.nets, services, thresholds)

    def card(self, services):
        """The card of the first network: the conditions and the latent dimensions of different seeds do not match."""
        return self.nets[0].card(services)


def save(path, nets, services, thresholds):
    torch.save({"nets": [m.saved() for m in nets], "services": list(services),
                "thresholds": None if thresholds is None else torch.as_tensor(np.asarray(thresholds))}, path)


def load(path):
    """-> (model, services, thresholds) from save: an Orcrist, or an Ensemble when it was one."""
    f = torch.load(path, map_location="cpu", weights_only=True)
    nets, thr = [Orcrist.restored(n) for n in f["nets"]], f["thresholds"]
    model = nets[0]
    if len(nets) > 1:
        model = Ensemble(nets[0].version, [m.params["SEED"] for m in nets],
                         **{k: v for k, v in nets[0].params.items() if k in HP and k != "SEED"})
        model.nets = nets
        model._summary()
    return model, f["services"], None if thr is None else thr.numpy()
