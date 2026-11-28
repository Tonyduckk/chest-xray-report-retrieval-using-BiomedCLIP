"""Identical gallery, tie rule and clinical event denominators for all checkpoints."""
import numpy as np
import pandas as pd

from model import eligible


def setup(rows, bank):
    perm = np.random.default_rng(2026).permutation(len(rows))
    return dict(rows=rows, labels=bank["labels"].cpu().numpy(), teacher=bank["teacher"].cpu().numpy(),
                perm=perm, allowed=eligible(rows,rows)[:,perm])


def event_score(counts):
    pn,nn,pk,nk,pf,nf = np.moveaxis(np.asarray(counts,dtype=float),-1,0)
    return 0.5*((pk-pf)/pn + (nk-nf)/nn)


def summarize(top, env):
    y = env["labels"]
    r = y[top]
    p,n = y==1,y==2
    events = np.stack([p.sum(1),n.sum(1),(p&(r==1)).sum(1),(n&(r==2)).sum(1),
                       (p&(r==2)).sum(1),(n&(r==1)).sum(1)],axis=1)
    pn,nn,pk,nk,pf,nf = events.sum(0)
    assert pn and nn
    tc = np.einsum("ij,ij->i",env["teacher"],env["teacher"][top]).clip(-1,1)
    counts = np.bincount(top,minlength=len(y))
    text_groups = env["rows"].report_group.to_numpy()[top]
    stats = dict(clinical=float(event_score(events.sum(0))), pos_keep=pk/pn, neg_keep=nk/nn,
                 pos_flip=pf/pn, neg_flip=nf/nn, teacher=float(tc.mean()),
                 concentration=float(counts.max()/len(y)), unique=int(np.count_nonzero(counts)),
                 text_concentration=float(np.unique(text_groups,return_counts=True)[1].max()/len(y)))
    return stats, events, tc


def evaluate(scores, env, *, details=False):
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite similarity")
    perm = env["perm"]
    top = perm[np.where(env["allowed"],scores[:,perm],-np.inf).argmax(1)]
    stats, events, tc = summarize(top, env)
    if not details:
        return stats
    order = perm[np.argsort(-scores[:,perm],axis=1,kind="stable")]
    stats["uid_r5"] = (order[:,:5]==np.arange(len(top))[:,None]).any(1).mean()
    rows = env["rows"]
    pairs = pd.DataFrame(dict(query_uid=rows.uid.to_numpy(), top1_uid=rows.uid.to_numpy()[top],
                         reference_report=rows.report.to_numpy(), retrieved_report=rows.report.to_numpy()[top]))
    return stats, pairs, events, tc
