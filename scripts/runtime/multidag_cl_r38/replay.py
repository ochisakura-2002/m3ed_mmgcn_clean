"""Rebuild R37 MELD Dev probabilities from authenticated R35/R36 scores without a model."""
from hashlib import sha256
import json
from math import isclose

import torch

from scripts.runtime.multidag_cl_r3_screen.evidence import require
from scripts.runtime.multidag_cl_r35.assets import SEEDS
from scripts.runtime.multidag_cl_r37_meld import analysis as r37
from scripts.runtime.multidag_cl_r37_meld import verify

R37_HEAD = "5460cb821d1b81bdd1c0c125dee79480e6af04f8"
R37_SHA = "3322591fde436b9d235b84816d7a4db0b1d45851fac96a3a8152de272641e38b"
# From [last_]confusion.csv and [last_]per_seed.csv of the pinned R37 return.
# Each digest covers all six modes' 7x7 counts with mode and seed in sorted order.
# Dev CE tuples follow SEEDS (42, 100, 2024, 2026, 3407).
CONFUSION = {
    "best": "967f2cf6f58b8bcfa65c8bcb5745f05475485cae227b50aeb7d5cc873e439f5e",
    "last": "d8ed51d4c9e8335da64c6201b663360f984ffb218645db15d6d24808e84449d3",
}
CE = {
    "best": {
        "a_long": (1.0383953609500476, 1.0268187463251826, 1.058730117657298, 1.040246219801718, 1.0335359235052461),
        "b_dual": (1.0247472103684774, 1.0253303190804854, 1.0435120446194333, 1.0265528160951132, 1.0380177902249208),
        "b_long": (1.0527040448795433, 1.0321267621148194, 1.0758903764197563, 1.0423613976374053, 1.043846571174701),
        "long192": (1.247185982160256, 1.1151047644592722, 1.2652627884896812, 1.1160317079247244, 1.1135452032057913),
        "mix_a": (1.033258671443621, 1.0278324316881622, 1.0456249392964598, 1.029114556607097, 1.047917481643706),
        "mix_b": (1.0369283187048868, 1.0334861738396943, 1.0546565565547201, 1.0308665488255415, 1.0723156240009772),
    },
    "last": {
        "a_long": (1.0719046427753403, 1.0769516718028878, 1.0720262071617341, 1.0763541784096808, 1.0843449021497553),
        "b_dual": (1.073540312672524, 1.0851041072507315, 1.075352924297968, 1.0712987760151331, 1.079948758417669),
        "b_long": (1.083206088138308, 1.0929860258773707, 1.0880239540220626, 1.0869901247698994, 1.0994226458968785),
        "long192": (1.247185982160256, 1.2625641879112974, 1.2652627884896812, 1.245515796651618, 1.278889273028532),
        "mix_a": (1.0927221552509994, 1.0914996067916107, 1.0824677345696183, 1.0745835904797674, 1.0826033292090171),
        "mix_b": (1.1057397449055182, 1.1105096006159447, 1.1030116563635703, 1.0853060850425218, 1.0973577427040297),
    },
}


@torch.no_grad()
def probabilities(records, shared, endpoint):
    """Preserve R37's CPU double precision, term order and within-seed arithmetic."""
    require(endpoint in CONFUSION and shared, "invalid R37 endpoint or seed inventory")
    require(set(records) == {(m, s) for m in r37.ORDER[:-1] for s in shared},
            "incomplete or unexpected R37 score inventory")
    out = {}
    for seed in sorted(shared):
        scores = {m: torch.as_tensor(records[m, seed][endpoint], dtype=torch.float64, device="cpu")
                  for m in r37.ORDER[:-1]}
        scores["shared"] = shared[seed].double()
        size = scores["shared"].shape
        require(len(size) == 2 and size[0] and size[1] == len(r37.r35.LABELS)
                and all(v.device.type == "cpu" and v.shape == size and torch.isfinite(v).all()
                        for v in scores.values()), "invalid R37 Dev scores")
        probs = {m: z.softmax(1) for m, z in scores.items()}
        for mode, weights in {**r37.CONTROLS, **r37.MIXES}.items():
            if mode != "long192":
                probs[mode] = sum(probs[m]*w for m, w in zip(r37.ORDER, weights) if w)/100
        out.update({(m, seed): p for m, p in probs.items()})
    return out


def _anchor(endpoint, results, tiny):
    rows = [[m, s, results[m, s][3]] for m, s in sorted(results)]
    digest = sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
    if not tiny:
        require(digest == CONFUSION[endpoint], f"R37 {endpoint} confusion mismatch")
        for mode, seed in results:
            expected = CE[endpoint][mode][SEEDS.index(seed)]
            require(isclose(results[mode, seed][1]["dev_ce"], expected, rel_tol=0, abs_tol=1e-12),
                    f"R37 {endpoint} CE mismatch: {mode}/{seed}")
    return digest


@torch.no_grad()
def load(paths36, paths35, data, *, tiny=False):
    """Verify both historical archives, then all six R37 rows per seed and endpoint."""
    records, controls, proof = verify.load(paths36, paths35, data, tiny=tiny)
    labels, shared = data[3:]
    digests = {}
    matrices = 0
    for endpoint in CONFUSION:
        results = dict(controls[endpoint])
        results.update(r37.evaluate(records, shared, labels, endpoint, controls=False, tiny=tiny))
        digests[endpoint] = _anchor(endpoint, results, tiny)
        probs = probabilities(records, shared, endpoint)
        for key, (pred, rates, _, _) in results.items():
            ce = -probs[key].gather(1, labels[:, None]).log().mean().item()
            require(torch.equal(pred, probs[key].argmax(1))
                    and isclose(ce, rates["dev_ce"], rel_tol=0, abs_tol=1e-12),
                    f"R38 probability replay mismatch: {endpoint}/{key}")
        matrices += len(results)
    require(matrices == 12*len(shared), "incomplete R37 replay")
    proof["r37"] = dict(sha256=None if tiny else R37_SHA, head="synthetic" if tiny else R37_HEAD,
                        synthetic=tiny, matrices=matrices, confusion_sha256=digests,
                        forwards=0, updates=0)
    return records, proof
