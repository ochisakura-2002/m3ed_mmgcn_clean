"""Report the registered R04 preflight receipts without running any probes."""

import argparse
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
import sys

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD_COUNTERS, validate_hold
from scripts.runtime.multidag_cl_v2_r04.spec import SCHEMA, TASK, UPDATES
from scripts.workflows.benchmarks.run_merc_v2_r03 import git


def all_true(flags):
    return bool(flags) and all(value is True for value in flags.values())


def outside_rows(tree, prefix=""):
    if "outside" in tree:
        if type(tree["outside"]) is not int or not 0 <= tree["outside"] <= tree["values"]:
            raise ValueError(f"Invalid out-of-bound count for {prefix}")
        if tree["outside"]:
            yield prefix, {key: tree[key] for key in ("outside", "values", "max_absolute", "max_tolerance_ratio")}
        return
    for key, value in tree.items():
        if isinstance(value, dict):
            yield from outside_rows(value, f"{prefix}.{key}" if prefix else key)


def summarize(manifest, head):
    errors, issues, records = [], [], {}
    result = {"head": head, "receipt_sha256": {}, "receipt_status": {}, "test_counters": {},
              "optimizer_updates": {}, "real_inferences": {}, "batch_state": None}

    def check(condition, message):
        if not condition:
            errors.append(message)
        return bool(condition)

    for name in ("state", "structure", "preflight"):
        try:
            raw = (manifest / f"{name}.json").read_bytes()
            if name != "state":
                result["receipt_sha256"][f"{name}.json"] = sha256(raw).hexdigest()
            record = json.loads(raw)
            if not isinstance(record, dict):
                raise ValueError("expected a JSON object")
            records[name] = record
            result["test_counters"][name] = {key: record.get(key) for key in HOLD_COUNTERS}
            if name == "state":
                result["batch_state"] = {key: record.get(key) for key in
                                         ("batch_id", "date", "git_head", "phase", "failure", "classification")}
            else:
                result["receipt_status"][name] = record.get("status")
                check(record.get("status") == "PASS", f"{name}.json did not pass")
            validate_hold(record)
        except (OSError, ValueError) as error:
            errors.append(f"{name}.json: {error}")

    counters = {name: records[name] for name in ("structure", "preflight") if name in records}
    if "preflight" in records:
        probes = records["preflight"].get("probes")
        if isinstance(probes, dict):
            counters["gpu_probes"] = probes
            if isinstance(probes.get("resources"), dict):
                counters["resource_probe"] = probes["resources"]
    for name, record in counters.items():
        for key in ("optimizer_updates", "real_inferences"):
            count = record.get(key)
            result[key][name] = count
            check(type(count) is int and count == 0, f"{name}: {key} must be zero")

    if len(records) == 3:
        try:
            state, structure, gpu = (records[name] for name in ("state", "structure", "preflight"))
            check(state["task"] == TASK and state["schema"] == f"{SCHEMA}_batch_v1"
                  and state["mode"] == gpu["mode"] == "formal", "Receipts must belong to a formal R04 batch")
            check(state["git_head"] == head, "Batch HEAD differs from the current HEAD")
            check(state["phase"] in ("preflight_passed", "training", "training_paused", "analysis", "complete")
                  and not state.get("failure") and state.get("classification", {}).get("status") != "INVALID",
                  "Batch state does not record a successful preflight")
            check(state["source_sha256"] == structure["source_sha256"] == gpu["source_sha256"],
                  "Receipts disagree on batch source identity")
            for name in ("structure", "preflight"):
                check(result["receipt_sha256"][f"{name}.json"] == state[f"{name}_sha256"],
                      f"{name}.json bytes differ from the registered SHA256")
            check(gpu["structure_sha256"] == state["structure_sha256"], "GPU receipt refers to a different structure receipt")

            history = structure["history"]
            historical_identity = history["identity"]
            result["history"] = {key: history[key] for key in ("status", "assets")}
            result["history"]["frozen_source"] = historical_identity["source_policy"]
            check(history == gpu["history"] and history["status"] == "CERTIFIED"
                  and all(history["assets"][name]["status"] == "BYTE_IDENTITY_PASS" for name in ("original", "paired")),
                  "V1 history is uncertified or differs between receipts")
            population, sampler = structure["population"], structure["sampler_sha256"]
            result["population_and_sampler"] = {
                "population": population, "projection_sha256": structure["projection_sha256"],
                "sampling_batches": len(structure["batches"]), "sampler_sha256": sampler,
                "passed": check(population == {"train": {"dialogues": 100, "utterances": 4830},
                                               "dev": {"dialogues": 20, "utterances": 980}}
                                and len(structure["batches"]) == UPDATES
                                and sampler == gpu["sampler_sha256"] == historical_identity["sampler_sha256"],
                                "Population or sampling tape evidence differs"),
            }

            probes = gpu["probes"]
            initial, first = probes["initial_gradients"], probes["first_update"]
            common, private = gpu["initialization"]["all_sha256"], probes["private_initialization"]
            result["initialization_and_rng"] = {
                "common_sha256": common, "private_sha256": private["sha256"], "private_seed": private["seed"],
                "rng_chain_sha256": gpu["rng_chain_sha256"], "first_update_batch_shape": first["batch_shape"],
                "passed": check(common == historical_identity["p_initialization_sha256"]
                                and all(initial[key] is True for key in ("logits_bitwise", "l0_bitwise", "rng_preserved"))
                                and first["logits_bitwise"] is True
                                and first["signature"][0] == historical_identity["first_training_rng_sha256"],
                                "Initialization or RNG qualification did not pass"),
            }
            math = probes["mathematics"]
            derivatives = probes["mixed_derivatives"]
            result["mathematics_and_gradients"] = {
                "mixed_derivatives": derivatives, "first_gradient_norms": initial["first_gradient_norms"],
                "passed": check(bool(math["comparisons"]) and not dict(outside_rows(math["comparisons"]))
                                and all(row.get("exact", True) is True for row in math["comparisons"].values())
                                and all_true(math["zero_support"])
                                and [derivatives["current_same"], derivatives["current_same_other"]] == derivatives["analytic"]
                                and initial["shared_preclip_gradients_bitwise"] is True
                                and all(probes["source_gradients"][name]["future_padding_other_dialogue_max"] == 0.0
                                        for name in ("injection_s", "injection_o")),
                                "Mathematics or gradient qualification did not pass"),
            }
            online = probes["deployment"]
            parity = online["path_parity"]
            online_domain = {name: online["domain"][name] for name in ("dense", "scan")}
            native = {name: {"numeric": parity[name]["numeric"], **online["source_and_cache"][name]}
                      for name in ("scan", "step")}
            logits = {name: parity[name]["logits"]["outside"] for name in native}
            argmax = {name: parity[name]["argmax_changes"] for name in native}
            result["mandatory_online"] = {
                "tolerance": online["tolerance"], "length": online["length"],
                "logit_outside": logits, "argmax_changes": argmax,
                "passed": check(parity["required_pass"] is True and online["step_interleaved_and_reset_exact"] is True
                                and parity["deploy_dense_equal"] is True and not any(logits.values()) and not any(argmax.values())
                                and all(all_true(parity[name]["metadata"])
                                        and parity[name]["numeric"]["current_coeff"]["outside"] == 0 for name in native)
                                and not dict(outside_rows(online["fixed_h0"])) and not dict(outside_rows(online_domain)),
                                "Mandatory online qualification did not pass"),
            }
            result["native_tensor_exceedances"] = dict(outside_rows(native))
            if result["native_tensor_exceedances"] or parity["all_native_tensor_bounds_pass"] is False:
                issues.append("Native tensor values exceeded the recorded tolerance")

            resources = probes["resources"]
            ratio, target = resources["step_p95_ratio"], resources["step_p95_review_target"]
            v1, r04 = (resources[name]["step_p95_ms"] for name in ("V1", "R04"))
            check(all(isfinite(value) and value > 0 for value in (v1, r04, ratio, target))
                  and isclose(ratio, r04 / v1) and resources["step_p95_meets_review_target"] is (ratio <= target),
                  "Inconsistent measured Step P95 or review result")
            result["step_p95"] = {"v1_ms": v1, "r04_ms": r04, "ratio": ratio, "review_target": target,
                                  "meets_review_target": ratio <= target}
            if ratio > target:
                issues.append("Step P95 ratio exceeds the resource review target")
            free, disk = resources["cuda_free_before_bytes"], resources["output_disk_free_bytes"]
            required = resources["R04"]["train_peak_allocated_bytes"] + resources["R04"]["adamw_two_moment_bytes"]
            result["gpu_memory"] = {
                "gpu": gpu["environment"]["gpu"], "free_bytes": free, "peak_plus_optimizer_bytes": required,
                "passed": check(resources["device"] == "cuda:0" and "V100" in gpu["environment"]["gpu"]
                                and 0 < required < free, "GPU memory qualification did not pass"),
            }
            minimum_disk = 512 * (1 << 20)  # Existing threshold in the R04 resource probe.
            result["disk"] = {"free_bytes": disk, "minimum_free_bytes": minimum_disk,
                              "passed": check(disk >= minimum_disk, "Disk qualification did not pass")}
        except (KeyError, IndexError, TypeError, AttributeError, ValueError) as error:
            errors.append(f"Incomplete or invalid R04 receipt evidence: {error}")
    result.update(status="FAIL" if errors else "PASS WITH ISSUES" if issues else "PASS", errors=errors, issues=issues)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest_dir", type=Path, help="Batch directory containing state.json, structure.json and preflight.json")
    args = parser.parse_args(argv)
    result = summarize(args.manifest_dir, git("rev-parse", "HEAD"))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return int(result["status"] == "FAIL")


if __name__ == "__main__":
    sys.exit(main())
