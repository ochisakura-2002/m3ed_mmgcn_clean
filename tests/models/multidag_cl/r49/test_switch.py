"""Synthetic-only CPU checks of R49 identity, graph replay and isolated switches."""
import unittest

import torch
from torch.nn import functional as F

from scripts.runtime.multidag_cl_r49 import switch
from models.multidag_cl.deep_integrated_003.model import BLOCKS, FACTOR, RAW
from scripts.runtime.multidag_cl_paper_validation import ablation, training
from scripts.runtime.multidag_cl_parallel_study.meld_model import DIMS
from scripts.runtime.multidag_cl_seed_study import models


def fixture(ds, seed):
    mel = ds == "meld"
    ids = torch.tensor([[7, 4, 7, 7, 4, 7, 4, 4], [4, 7, 4, 7, 4, -1, -1, -1],
                        [7, 7, -1, -1, -1, -1, -1, -1]])
    if mel:
        ids[0] = torch.tensor([7, 4, 7, 7, 4, 2, 7, 2])
    mask = ids.ge(0)
    rng = torch.Generator().manual_seed(seed)
    dims = DIMS if mel else RAW
    features = {k: torch.randn(*ids.shape, dims[v], generator=rng) * mask[..., None]
                for k, v in (("audio", "A"), ("visual", "V"), ("text", "T"))}
    if mel:
        features["visual"][0, 3] = 0
        features["audio"][0, 4] = 0
        features["visual"][0, 2] = 0
        features["visual"][1, 2] = 0
        return dict(features, speakers=ids, mask=mask)
    return dict({k + "_features": v for k, v in features.items()},
                speaker_ids_int=ids, attention_mask=mask, lengths=mask.sum(1))


def references(speakers):
    pairs = {}
    for i, line in enumerate(speakers.tolist()):
        last = {}
        for j, speaker in enumerate(line):
            if speaker < 0:
                break
            if speaker in last:
                pairs[i, j] = {"S": last[speaker], "M": j-1}
            last[speaker] = j
    return pairs


class _Oracle:
    """Construct one shared index explicitly and recompute the visibility gate."""
    def _source(self, node, factors, speakers, visible, mask):
        lookup = node.new_zeros((*mask.shape, mask.shape[1]))
        for pos, prior in references(speakers).items():
            r = self.rule
            if self.target == pos:
                r = "S" if r == "M" else "M"
            i, j = pos
            lookup[i, j, prior[r]] = 1.
        delta = {}
        for n, key in enumerate(BLOCKS):
            x = factors[key]
            ok = visible[..., n:n+1]
            gate = ok & torch.bmm(lookup, ok.float()).bool()
            delta[key] = (x - torch.bmm(lookup, x)) * gate
        t = factors["T"]
        a, v = delta["A"], delta["V"]
        shift = torch.tanh(F.linear(torch.cat([delta["T"], a, v, t*a, t*v], -1),
                                    self.change.weight))
        return torch.cat([node[..., :-FACTOR], node[..., -FACTOR:] + 0.5 * shift], -1)


class _IOracle(_Oracle, ablation._Iemocap):
    pass


class _MOracle(_Oracle, ablation._Meld):
    pass


class SwitchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    @torch.no_grad()
    def verify(self, ds, rule):
        mel = ds == "meld"
        seed = 42
        arm = "no_prototype" if rule == "S" else "adjacent_matched"
        base = models.build(arm, mel, seed).eval()
        # Exercise nonzero changes without any optimizer or real weights.
        base.change.weight.normal_(std=.03, generator=torch.Generator().manual_seed(200))
        state = base.state_dict()
        net = switch.build(ds, rule, seed, state, "cpu")
        original = {k: p.clone() for k, p in net.named_parameters()}
        oracle = (_MOracle if mel else _IOracle)(seed, deploy=True)._configure("no_prototype").eval()
        oracle.load_state_dict(net.state_dict(), strict=True)
        inputs = [fixture(ds, 47), fixture(ds, 55)]
        frozen_inputs = [{k: t.clone() for k, t in args.items()} for args in inputs]
        gold, changed, stitched, targets = [], [], [], []
        for args in inputs:
            mask = args["mask" if mel else "attention_mask"]
            speakers = args["speakers" if mel else "speaker_ids_int"]
            oracle.rule, oracle.target = rule, None
            original_z = training.logits(oracle(**args))
            self.assertTrue(torch.equal(original_z, training.logits(base(**args))))
            oracle.rule = "M" if rule == "S" else "S"
            other_z = training.logits(oracle(**args))
            self.assertTrue(torch.equal(original_z[:, 0], other_z[:, 0]))
            oracle.rule = rule
            local_z = original_z.clone()
            locations = torch.zeros_like(mask)
            for pos, prior in references(speakers).items():
                if prior["S"] != prior["M"]:
                    locations[pos] = True
                    oracle.target = pos
                    z = training.logits(oracle(**args))
                    local_z[pos] = z[pos]
            # A previous node's change must not enter a later local target.
            self.assertFalse(torch.equal(other_z[locations], local_z[locations]))
            self.assertFalse(torch.equal(original_z[locations], local_z[locations]))
            targets.append(int(locations.sum()))
            for dest, z in ((gold, original_z), (changed, other_z), (stitched, local_z)):
                dest.extend(z[mask].tolist())

        native = switch.native(net, inputs)
        self.assertEqual(native, gold)
        self.assertEqual(switch.cross(net, inputs), changed)
        audit = {}
        self.assertEqual(switch.local(net, inputs, native, audit=audit), stitched)
        self.assertEqual(audit["targets"], sum(targets))
        self.assertEqual(audit["individual_checks"], len(inputs))
        self.assertLess(audit["batch_passes"], sum(targets))
        self.assertEqual(native, gold)
        self.assertEqual(switch.native(net, inputs), native)
        self.assertTrue(all(torch.equal(original[k], p) for k, p in net.named_parameters()))
        self.assertTrue(all(torch.equal(prev[k], t) for prev, args in zip(frozen_inputs, inputs)
                            for k, t in args.items()))
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in net.parameters()))
        with self.assertRaises(ValueError):
            switch.local(net, inputs, changed)
        with self.assertRaises(ValueError):
            switch.local(net, inputs, native[:-1])

    def test_iemocap_s(self):
        self.verify("iemocap", "S")

    def test_iemocap_m(self):
        self.verify("iemocap", "M")

    def test_meld_s(self):
        self.verify("meld", "S")

    def test_meld_m(self):
        self.verify("meld", "M")

    def test_reject_identity_drift(self):
        state = models.build("no_prototype", False, 42).state_dict()
        for rule, seed, weights in (("A", 42, state), ("M", 100, state),
                                    ("S", 42, {**state, "change.weight": state["change.weight"].double()}),
                                    ("S", 42, {k: p for k, p in state.items() if k != "change.weight"})):
            with self.assertRaises(ValueError):
                switch.build("iemocap", rule, seed, weights, "cpu")
        net = switch.build("iemocap", "S", 42, state, "cpu")
        args = fixture("iemocap", 99)
        with self.assertRaises(ValueError):
            switch.native(net, [dict(args, without_change=True)])
        net.strength = 1.
        with self.assertRaises(ValueError):
            switch.cross(net, [args])


if __name__ == "__main__":
    unittest.main()
