"""Score sealed predictions against reference permittivity, then audit propagation mismatch."""

import hashlib
import json
import numpy as np
from 物理修正 import (
    BASE,
    CASES,
    HERE,
    OUTPUTS,
    Forward,
    as_complex,
    load_matrices,
    norm,
    report_residual,
    write,
)


def ap(x, y):
    y = y.ravel()
    x = x.ravel()
    order = np.argsort(-x, kind="stable")
    last = np.flatnonzero(np.r_[x[order][:-1] != x[order][1:], True])
    tp = y[order].cumsum()[last]
    return np.sum(np.diff(np.r_[0, tp]) * tp / (1 + last)) / np.sum(y)


def main():
    for line in (HERE / "封存预测.sha256").read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest
    rows = []
    audit = []
    for name, nt in CASES.items():
        truth = np.load(BASE / f"data/test/IF/{name}/epsilon_gt.npy")[0].astype(float)
        with np.load(HERE / f"{name}_predictions.npz") as maps:
            vals = {k: maps[k] for k in ("baseline", "anchor", "selected")}
        official = json.loads((OUTPUTS / f"{name}_N{nt}/metrics.json").read_text())[
            "metrics"
        ]["rrmse"]
        for variant, x in vals.items():
            err = np.sqrt(np.mean(((x - truth) / truth) ** 2))
            if variant == "baseline":
                assert abs(err - official) < 2e-7
            rows.append(
                dict(
                    case=name,
                    angles=nt,
                    variant=variant,
                    rrmse=err,
                    ap_all=ap(x, truth > 1.2),
                    ap_core=ap(x, truth > 2),
                )
            )
        data, q = load_matrices(name)
        for variant, x in [
            ("benchmark_reference", truth),
            ("selected", vals["selected"]),
        ]:
            chi = x.ravel(order="F") - 1
            ids = np.flatnonzero(abs(chi) > 1e-12)
            fw = Forward(data, q, ids)
            f = fw.solve(chi[ids])[0]
            obs = as_complex(data, "E_s", 0)
            train = np.arange(len(f)) % 4 != 0
            gains, r = report_residual(f, obs, train)
            audit.append(
                dict(
                    case=name,
                    variant=variant,
                    raw_hold_res=norm((f - obs)[~train]) / norm(obs[~train]),
                    gain_hold_res=norm(r[~train]) / norm(obs[~train]),
                    min_gain=np.min(abs(gains)),
                    max_gain=np.max(abs(gains)),
                )
            )
    write("三件实物评分.csv", rows)
    write("事后正演失配.csv", audit)
    print(*rows, sep="\n")
    print(*audit, sep="\n")


if __name__ == "__main__":
    main()
