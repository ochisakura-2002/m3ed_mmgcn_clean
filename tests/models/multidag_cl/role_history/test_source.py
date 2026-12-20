"""Verify the one PyTorch-generated source exception in an isolated interpreter."""

from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


REPOSITORY = Path(__file__).resolve().parents[4]


def _exercise(root):
    # This code runs only in the child. Import PyTorch after setting all temporary
    # directory variables so the real generated module lives inside this fixture.
    from torch.distributed.nn.jit import instantiator
    from scripts.runtime.multidag_cl_role_history.evidence import split_generated

    test = unittest.TestCase()
    scratch = Path(os.environ["TMPDIR"])
    generated_dir = Path(instantiator._TEMP_DIR.name)
    test.assertEqual(generated_dir.parent, scratch)
    test.assertEqual(generated_dir.resolve(), generated_dir)
    test.assertEqual(generated_dir, Path(instantiator.INSTANTIATED_TEMPLATE_DIR_PATH))
    import torch.distributed.rpc as rpc
    if rpc.is_available():
        module = instantiator.instantiate_non_scriptable_remote_module_template()
    else:
        # The Windows CPU wheel lacks the RRef type annotation. Exercise the
        # actual generator, loader and file bytes without making any RPC call.
        from typing import List
        with patch.object(rpc, "RRef", List, create=True):
            module = instantiator.instantiate_non_scriptable_remote_module_template()
    name = "_remote_module_non_scriptable"
    file = generated_dir / (name + ".py")
    test.assertIs(module, sys.modules[name])
    test.assertEqual(Path(module.__file__), file)
    test.assertEqual(Path(module.__spec__.origin), file)
    relative = file.relative_to(root).as_posix()
    original = file.read_bytes()
    expected = {name: sha256(original.replace(b"\r\n", b"\n")).hexdigest()}
    other = generated_dir / "ordinary_untracked.py"
    other.write_bytes(b"# unrelated temporary source\n")
    ordinary = {other.relative_to(root).as_posix(): sha256(other.read_bytes()).hexdigest()}
    sources = {**ordinary, relative: sha256(original).hexdigest()}
    test.assertEqual(split_generated(dict(sources), root=root), (ordinary, expected))

    def reject_or_retain(source, key=relative):
        # Retaining the path is also fail-closed. Candidate Git verification
        # will reject that untracked project source instead of omitting it.
        try:
            project, generated = split_generated(dict(source), root=root)
        except ValueError:
            return
        test.assertIn(key, project)
        test.assertEqual(project[key], source[key])
        test.assertEqual(generated, {})

    elsewhere = scratch / "different"
    elsewhere.mkdir()
    decoy = elsewhere / file.name
    decoy.write_bytes(original)
    key = decoy.relative_to(root).as_posix()
    reject_or_retain({key: sources[relative]}, key)
    reject_or_retain({relative: "0" * 64})
    for obj, attr, value in (
            (instantiator._TEMP_DIR, "name", str(elsewhere)),
            (instantiator, "INSTANTIATED_TEMPLATE_DIR_PATH", str(elsewhere)),
            (module, "__file__", str(decoy)),
            (module.__spec__, "origin", str(decoy))):
        with patch.object(obj, attr, value):
            reject_or_retain(sources)
    with patch.dict(os.environ, TMPDIR=str(elsewhere)):
        reject_or_retain(sources)
    with patch.dict(sys.modules):
        del sys.modules[name]
        reject_or_retain(sources)
    try:
        file.write_bytes(original + b"\n# diverges from the installed template\n")
        reject_or_retain({relative: sha256(file.read_bytes()).hexdigest()})
    finally:
        file.write_bytes(original)
    test.assertEqual(split_generated(dict(sources), root=root), (ordinary, expected))
    print("GENERATED_SOURCE_CHECK_PASS", flush=True)


class GeneratedSourceTest(unittest.TestCase):
    def test_real_template_and_spoofed_origins(self):
        tmp = REPOSITORY / "tmp"
        self.assertEqual(tmp.resolve(), tmp)
        tmp.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=tmp, prefix="role_history_source_") as work:
            root = Path(work)
            scratch = root / "tmp" / "role_history_runtime_A19y4Xb2"
            scratch.mkdir(parents=True)
            env = os.environ.copy()
            for key in ("TMPDIR", "TMP", "TEMP", "XDG_CACHE_HOME", "TORCH_HOME", "MPLCONFIGDIR"):
                env[key] = str(scratch)
            env.update(CUDA_VISIBLE_DEVICES="", CUDA_CACHE_DISABLE="1")
            command = ("import runpy,sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); "
                       "runpy.run_path(sys.argv[2])['_exercise'](Path(sys.argv[3]))")
            result = subprocess.run(
                [sys.executable, "-I", "-B", "-X", f"pycache_prefix={scratch / 'bytecode'}",
                 "-c", command, str(REPOSITORY), str(Path(__file__).resolve()), str(root)],
                cwd=root, env=env, capture_output=True, timeout=180,
            )
            self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))
            self.assertIn(b"GENERATED_SOURCE_CHECK_PASS", result.stdout)
