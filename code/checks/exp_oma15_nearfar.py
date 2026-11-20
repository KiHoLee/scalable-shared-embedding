"""Per-user TER and SER of the rate-matched uncoded OMA variants under the
SNR offsets of the near-far check (off6, off12: offsets spread evenly over
+-6 and +-12 dB), on the AG News test streams at U = 4, SNR 0, 5, 10, 15,
20 dB, decoding seed 777 + 10 snr as exp_pm_nearfar.py part peruser (so
none16 reproduces its oma rows, columns ser and sem_dist). No text model.
Output out/oma15_nearfar.csv (cond, scheme, snr_db, user, ter, ser_sem),
released as data/pm/pm_oma15_nearfar.csv (Section IV, 15-bit OMA)."""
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
    for cn in ("off6", "off12"):
        for snr in (0, 5, 10, 15, 20):
            seed = 777 + 10 * snr
            for s in ("none16", "none15_eq", "none15_rep", "spc", "spc_ml"):
                dec = pm.dec_oma(ids, snr, pm.COND[cn], seed) if s == "none16" else \
                    dec_variant(s, ids, snr, pm.COND[cn], seed, Mspc)
                d2 = dec.clone()
                d2[(d2 < 0) | (d2 >= src.V)] = src.unk
                err = (d2 != ids).float()
                cos = (src.Wn[ids] * src.Wn[d2]).sum(-1)
                for u in range(4):
                    rows.append([cn, s, snr, u, float(err[:, u].mean()), float(1 - cos[:, u].mean())])
                print(cn, s, snr, [round(float(err[:, u].mean()), 4) for u in range(4)], flush=True)
    write_csv(HERE / "out" / "oma15_nearfar.csv", ["cond", "scheme", "snr_db", "user", "ter", "ser_sem"], rows)


if __name__ == "__main__":
    main()
