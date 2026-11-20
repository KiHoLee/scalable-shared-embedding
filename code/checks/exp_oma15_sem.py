"""Text metrics of the rate-matched uncoded OMA variants on the AG News test
streams (U = 4), next to the released uncoded OMA (exp_pm.dec_oma).

Variants as in exp_oma15.py part uncoded (none15_eq, none15_rep, spc, spc_ml).
Every variant decodes with seed 777 + 10 snr in chunks of 100,000 frames,
as exp_pm.dec_oma, so all see the gains and noise of the released OMA
evaluation (pm_oma_coded_sem.csv, rows code none, adjacent, oor_rule unk).
Channels flat, fs4, fs8; SNR 0, 5, 10, 15, 20 dB. Output
out/oma15_sem.csv (channel, scheme, snr_db, frames, seed, ter_raw (decoded id
differs from the sent id), then ter_unk (after mapping out-of-range ids to
[UNK], the ser column of pm_oma_coded_sem.csv), ser_sem, err_tok_sim,
err_close, topic_acc, gtr_sim as exp_pm.Evaluator.score). The none16 rows
reproduce the released rows. Released as data/pm/pm_oma15_sem.csv
(Section IV, 15-bit OMA).
"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import exp_pm as pm  # noqa: E402
import rev_channel as rc  # noqa: E402
import exp_pm_oma as po  # noqa: E402
from sse_lib import DEVICE, write_csv  # noqa: E402
import exp_oma15 as e15  # noqa: E402


@torch.no_grad()
def dec_variant(scheme, ids, snr, cond, seed, Mspc, chunk=100_000):
    torch.manual_seed(seed)
    out = torch.empty_like(ids)
    for n0 in range(0, ids.shape[0], chunk):
        x_ids = ids[n0:n0 + chunk].to(DEVICE)
        x = e15.uncoded_frame(scheme, x_ids)
        r, w = rc.channel(x, snr, 4, **cond)
        out[n0:n0 + x_ids.shape[0]] = e15.uncoded_detect(scheme, r, w, Mspc).cpu()
    return out


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    src = pm.Source("bert")
    pd = src.dist().to(DEVICE)
    A, _ = po.table("spc", "bpsk", pd, src.V)
    Mspc = po.ml_matrix(A)
    ev = pm.Evaluator(src, 4, pm.Scorer())
    ids = ev.ids
    print(f"[clean] frames {ids.shape[0]} acc {ev.clean_acc:.4f}", flush=True)
    rows = []
    out = HERE / "out"
    for cn in ("flat", "fs4", "fs8"):
        for snr in (0, 5, 10, 15, 20):
            seed = 777 + 10 * snr
            for s in ("none16", "none15_eq", "none15_rep", "spc", "spc_ml"):
                if s == "none16":
                    dec = pm.dec_oma(ids, snr, pm.COND[cn], seed)
                else:
                    dec = dec_variant(s, ids, snr, pm.COND[cn], seed, Mspc)
                ter = float((dec != ids).float().mean())
                res = ev.score(dec)
                rows.append([cn, s, snr, ids.shape[0], seed, ter] + list(res))
                print(f"[sem] {cn} {s} {snr} dB ter {ter:.4f} ser {res[0]:.4f} topic {res[4]:.4f} "
                      f"gtr {res[5]:.4f} t={time.time() - t0:.0f}s", flush=True)
            write_csv(out / "oma15_sem.csv", ["channel", "scheme", "snr_db", "frames", "seed", "ter_raw",
                                              "ter_unk", "ser_sem", "err_tok_sim", "err_close",
                                              "topic_acc", "gtr_sim"], rows)


if __name__ == "__main__":
    main()
