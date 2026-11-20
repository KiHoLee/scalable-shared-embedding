"""Mean TER and SER of the rate-matched uncoded OMA variants on the AG News
test streams (U = 4) for the channel classes of pm_channel_eval.csv with
imperfect gains (nmse01, nmse05, nmse10) and SNR offsets (off6, off12),
SNR 0, 5, 10, 15, 20 dB, decoding seed 777 + 10 snr (none16 reproduces the
oma rows of pm_channel_eval.csv, columns ter and sem_dist). No text model.
Output out/oma15_classes.csv (cond, scheme, snr_db, ter, ser_sem), released
as data/pm/pm_oma15_classes.csv (Section IV, 15-bit OMA)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import exp_pm as pm  # noqa: E402
import exp_pm_oma as po  # noqa: E402
from sse_lib import DEVICE, write_csv  # noqa: E402
from exp_oma15_sem import dec_variant  # noqa: E402


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    src = pm.Source("bert")
    pd = src.dist().to(DEVICE)
    A, _ = po.table("spc", "bpsk", pd, src.V)
    Mspc = po.ml_matrix(A)
    ids, _ = src.streams(4)
    ids = ids.long()
    rows = []
    for cn in ("nmse01", "nmse05", "nmse10", "off6", "off12"):
        for snr in (0, 5, 10, 15, 20):
            seed = 777 + 10 * snr
            for s in ("none16", "none15_eq", "none15_rep", "spc", "spc_ml"):
                dec = pm.dec_oma(ids, snr, pm.COND[cn], seed) if s == "none16" else \
                    dec_variant(s, ids, snr, pm.COND[cn], seed, Mspc)
                d2 = dec.clone()
                d2[(d2 < 0) | (d2 >= src.V)] = src.unk
                ter = float((d2 != ids).float().mean())
                ser = float(1 - (src.Wn[ids] * src.Wn[d2]).sum(-1).mean())
                rows.append([cn, s, snr, ter, ser])
                print(cn, s, snr, round(ter, 4), round(ser, 4), flush=True)
    write_csv(HERE / "out" / "oma15_classes.csv", ["cond", "scheme", "snr_db", "ter", "ser_sem"], rows)


if __name__ == "__main__":
    main()
