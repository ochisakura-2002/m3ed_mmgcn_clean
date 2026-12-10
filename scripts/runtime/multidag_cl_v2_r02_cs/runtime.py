"""Training adapter around the frozen V1 model, objective and epoch transaction."""

from contextlib import contextmanager, nullcontext
from time import perf_counter

import torch
from torch.nn import functional as F

from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import CandidateRuntime, objectives, observe_dropout
from scripts.runtime.multidag_cl_fusion.runtime import state_digest, training_rng_identity
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from scripts.runtime.multidag_cl_ta_v0.training import TrainDevRuntime

from .pairing import generator, replay_batch
from .spec import ARM, ETA, STEPS, TRAINING, UPDATES


@contextmanager
def capture_first_affine(classifier):
    outputs = []
    handle = classifier[0].register_forward_hook(lambda module, args, output: outputs.append(output))
    try:
        yield outputs
    finally:
        handle.remove()


def captured_affine(outputs, mask):
    if (len(outputs) != 1 or outputs[0].shape != (*mask.shape, 300)
            or outputs[0].dtype != torch.float32 or not outputs[0].requires_grad):
        raise ValueError("expected one live FP32 [B,L,300] classifier preactivation")
    return outputs[0]


def mixed_tail(classifier, affine, dropout_rng):
    hidden = classifier[3](classifier[2](classifier[1](affine)))
    p = classifier[4].p
    keep = torch.rand(hidden.shape, generator=dropout_rng, device=hidden.device, dtype=torch.float32) >= p
    return classifier[5](hidden * keep * (1.0 / (1.0 - p)))


def cross_session_loss(classifier, affine, mask, labels, edges, weights, dropout_rng):
    valid = affine[mask]
    if not edges:
        return valid[:0].sum()
    left, right = torch.tensor(edges, device=affine.device, dtype=torch.long).unbind(1)
    weight = weights.to(device=affine.device)[:, None]
    mixed = weight * valid[left] + (1 - weight) * valid[right]
    logits = mixed_tail(classifier, mixed, dropout_rng)
    return F.cross_entropy(logits, labels[mask][left], reduction="sum") / max(1, len(valid))


def batch_turns(batch, dialogues):
    if batch["split"] != "train":
        raise ValueError("cross-Session training metadata is Train-only")
    labels = batch["labels"].cpu()
    mask = batch["attention_mask"].cpu()
    speakers = batch["speaker_ids_int"].cpu()
    flattened = []
    for did, ids, y, valid, slots in zip(batch["dialogue_ids"], batch["utterance_ids"], labels, mask, speakers):
        turns = dialogues[did]
        if (tuple(turn.uid for turn in turns) != tuple(ids) or [turn.label for turn in turns] != y[valid].tolist()
                or [int(turn.actor.endswith("M")) for turn in turns] != slots[valid].tolist()):
            raise ValueError("the Train collate identity/label/speaker differs from authenticated metadata")
        flattened.extend(turns)
    if len(flattened) != int(mask.sum()) or not bool((labels[~mask] == -100).all()):
        raise ValueError("invalid valid-target or padding population")
    return flattened


def rng_hashes(states):
    return {name: state_digest({"rng": value}) for name, value in states.items()}


class Runtime(CandidateRuntime):
    def __init__(self, datasets, *, experiment, data_identity, git_head, synthetic, enabled,
                 dialogues, reference=None, pair_trace=None, device=None):
        if type(enabled) is not bool or (not synthetic and (not enabled or reference is None or len(pair_trace or ()) != UPDATES)):
            raise ValueError("formal training needs the enabled recipe, P history and a complete pairing preflight")
        super().__init__(PRODUCT, datasets, experiment=experiment, data_identity=data_identity,
                         git_head=git_head, device="cpu" if synthetic else (device or "cuda:0"),
                         synthetic=synthetic, historical_pairing=reference.paired["pairing"] if reference else None)
        self.enabled, self.dialogues, self.pair_trace = enabled, dialogues, pair_trace
        self.reference_rng = reference.paired["rng_chain"] if reference else None
        if reference and (self.steps_per_epoch != STEPS or
                          json_identity(self.initialization) != json_identity(reference.paired["p"]["initialization"])):
            raise ValueError("initialization or budget differs from frozen V1")
        self.streams = {name: generator(name, self.device if name == "dropout" else "cpu")
                        for name in ("pairing", "lambda", "dropout")} if enabled else {}
        self.initial_private_rng = rng_hashes(self.private_rng_state())

    @property
    def identity(self):
        return {**super().identity, "schema": "multidag_cl_v2_r02_cs_checkpoint_v1", "candidate": ARM,
                "cross_session_enabled": self.enabled}

    def private_rng_state(self):
        return {name: rng.get_state() for name, rng in self.streams.items()}

    def train_step(self, batch):
        if self.optimizer_steps >= UPDATES:
            raise ValueError("registered training budget exhausted")
        start = perf_counter()
        cuda = self.device.type == "cuda"
        rng_before = json_identity(training_rng_identity(self.device))
        self.optimizer.zero_grad(set_to_none=True)
        capture = capture_first_affine(self.model.classifier) if self.enabled else nullcontext(None)
        with observe_dropout(self.model.classifier[4]) as calls, capture as outputs:
            output, main_ce = self.forward_batch(batch, split="train")
        if calls != [{"shape": [*output.mask.shape, 300], "training": True}]:
            raise ValueError("expected one original main-path dropout call")
        rng_real = json_identity(training_rng_identity(self.device))
        labels = batch["labels"].to(self.device)
        losses, counts = objectives(output, labels, main_ce)
        if self.formal_train_dev and len(set(counts.values())) != 1:
            raise ValueError("frozen formal TAV main/T/AV support differs")
        pair, new_seconds, live_bytes = None, None, None
        if self.enabled:
            if cuda:
                torch.cuda.synchronize(self.device)
            new_start = perf_counter()
            private_before = rng_hashes(self.private_rng_state())
            memory_before = torch.cuda.memory_allocated(self.device) if cuda else None
            turns = batch_turns(batch, self.dialogues)
            edges, weights, pair = replay_batch(turns, self.streams["pairing"], self.streams["lambda"])
            if self.pair_trace is not None and pair != self.pair_trace[self.optimizer_steps]:
                raise ValueError("actual Train pairing or lambda differs from the static preflight replay")
            affine = captured_affine(outputs, output.mask)
            cs = cross_session_loss(self.model.classifier, affine, output.mask, labels, edges, weights, self.streams["dropout"])
            losses["cs"] = cs
            # Preserve the exact V1 backward graph and accumulation order on a zero-pair batch.
            if edges:
                losses["objective"] = losses["objective"] + ETA * cs
            pair["private_rng_before"] = private_before
            pair["private_rng_after"] = rng_hashes(self.private_rng_state())
            if not edges and private_before != pair["private_rng_after"]:
                raise ValueError("zero-pair batch consumed a private random stream")
            if cuda:
                torch.cuda.synchronize(self.device)
                live_bytes = torch.cuda.memory_allocated(self.device) - memory_before
            new_seconds = perf_counter() - new_start
        after = json_identity(training_rng_identity(self.device))
        if after != rng_real or self.reference_rng is not None and [rng_before, after, calls] != self.reference_rng[self.optimizer_steps]:
            raise ValueError("main dropout/RNG differs from the frozen V1 stream")
        if not all(bool(torch.isfinite(loss)) for loss in losses.values()):
            raise ValueError("nonfinite V2-R02-CS objective")
        losses["objective"].backward()
        clip = TRAINING["gradient_clip"]
        norm = float(torch.nn.utils.clip_grad_norm_(self.training_parameters(), clip, error_if_nonfinite=True))
        self.optimizer.step()
        if cuda:
            torch.cuda.synchronize(self.device)
        if json_identity(training_rng_identity(self.device)) != after:
            raise ValueError("backward or optimizer unexpectedly advanced the main RNG")
        self.optimizer_steps += 1
        return {"step": self.optimizer_steps, "valid_targets": counts["hard_ce"], "denominators": counts,
                **{name: float(loss.detach()) for name, loss in losses.items()}, "pairing": pair,
                "gradient_norm": norm, "clipped": norm > clip, "dropout": calls,
                "rng_before_sha256": rng_before, "rng_after_sha256": after,
                "update_seconds": perf_counter() - start, "auxiliary_seconds": new_seconds,
                "auxiliary_live_allocated_delta_bytes": live_bytes}

    def save_epoch(self, directory, *, epoch, dev, epoch_complete=True):
        self.history[-1].update(fit_seconds=self.last_eval_seconds, dev_seconds=self.dev_seconds)
        return TrainDevRuntime.save_epoch(self, directory, epoch=epoch, dev=dev, epoch_complete=epoch_complete)

    def checkpoint_payload(self, epoch, *, epoch_complete=True):
        return {**super().checkpoint_payload(epoch, epoch_complete=epoch_complete),
                "private_rng_state": self.private_rng_state(), "sampler_cursor": self.optimizer_steps}

    def validate_checkpoint(self, checkpoint):
        super().validate_checkpoint(checkpoint)
        states = checkpoint["private_rng_state"]
        if set(states) != set(self.streams) or checkpoint["sampler_cursor"] != checkpoint["optimizer_steps"]:
            raise ValueError("invalid private RNG or sampler cursor in checkpoint")
        for name, state in states.items():
            probe = generator(name, self.device if name == "dropout" else "cpu")
            probe.set_state(state)
        previous = self.initial_private_rng
        for epoch in checkpoint["history"]:
            for step in epoch["steps"]:
                index = step["step"] - 1
                pair = step["pairing"]
                if self.enabled:
                    trace = {k: v for k, v in pair.items() if not k.startswith("private_rng_")}
                    if (pair["private_rng_before"] != previous or pair["real_denominator"] != step["valid_targets"]
                            or self.pair_trace is not None and trace != self.pair_trace[index]):
                        raise ValueError("checkpoint pairing/RNG chain differs")
                    previous = pair["private_rng_after"]
                elif pair is not None:
                    raise ValueError("OFF checkpoint contains pairing evidence")
                if self.reference_rng is not None and [step["rng_before_sha256"], step["rng_after_sha256"],
                                                        step["dropout"]] != self.reference_rng[index]:
                    raise ValueError("checkpoint main RNG differs from the V1 tape")
        if rng_hashes(states) != previous:
            raise ValueError("checkpoint private RNG state does not match the last update")

    def resume(self, path):
        checkpoint = super().resume(path)
        for name, rng in self.streams.items():
            rng.set_state(checkpoint["private_rng_state"][name])
        return checkpoint
