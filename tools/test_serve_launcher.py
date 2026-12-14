"""`rhyolite serve` hands the Python server what was typed, with only a leading MODEL (.rhyolite or .basalt) turned into
--model; the kit scripts build and launch bin/rhyolite[-protected].

    BASALT_BIN=bin/rhyolite python3 -m unittest tools.test_serve_launcher
"""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE = Path(os.environ.get("BASALT_BIN", ROOT / "bin" / "rhyolite")).resolve()


@unittest.skipUnless(ENGINE.is_file(), "build bin/rhyolite first")
class ServeLauncher(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name).resolve()
        self.dir = d
        (d / "m.basalt").write_text("")
        (d / "m.rhyolite").write_text("")
        (d / "c.json").write_text("{}")
        self.out = d / "argv.txt"
        stub = d / "python"                            # records its arguments, one per line
        stub.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > "{self.out}"\n')
        stub.chmod(0o755)
        self.stub = stub

    def tearDown(self):
        self.tmp.cleanup()

    def served(self, *args: str) -> list[str]:
        r = subprocess.run([str(ENGINE), "serve", *args, "--python", str(self.stub)], capture_output=True, text=True, cwd=self.dir)
        self.assertEqual(r.returncode, 0, r.stderr)
        argv = self.out.read_text().splitlines()
        self.assertEqual(argv[:2], ["-m", "serve.server"])
        self.assertEqual(argv[2:4], ["--engine-bin", str(ENGINE)])
        return argv[4:]

    def test_option_values_pass_through(self):
        self.assertEqual(self.served("--config", "c.json", "--parallel", "4"), ["--config", str(self.dir / "c.json"), "--parallel", "4"])

    def test_first_bare_argument_is_the_model(self):
        for name in ("m.rhyolite", "m.basalt"):
            self.assertEqual(self.served(name, "--parallel", "4"), ["--model", str(self.dir / name), "--parallel", "4"])

    def test_later_bare_word_is_not_a_model(self):
        self.assertEqual(self.served("--max-context", "4096", "--parallel", "4", "--config", "c.json"),
                         ["--max-context", "4096", "--parallel", "4", "--config", str(self.dir / "c.json")])


@unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "the kit needs bash")
class SamplerKit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "kit checkout"
        for name in ("bin", "profiles", "kit"):
            (self.root / name).mkdir(parents=True)
        for file in ("rhyolite-serve.sh", "build.sh"):
            shutil.copy(ROOT / "kit" / file, self.root / "kit")
        self.env = {"PATH": f"{self.root}/bin:{os.environ['PATH']}", "JOBS": "1"}
        (self.root / "m.rhyolite").touch()
        (self.root / "profiles/qwen4-35b-a3b-rtx5060ti.prof").write_text("seed")
        for file in ("rhyolite", "rhyolite-protected", "cmake"):
            stub = self.root / "bin" / file
            stub.write_text('#!/bin/sh\nprintf "%s\\n" "$0" "$@" >> argv\n')
            stub.chmod(0o755)

    def kit(self, script, *args, status=0):
        out = self.root / "argv"
        out.unlink(missing_ok=True)
        r = subprocess.run(["bash", f"kit/{script}.sh", *args], cwd=self.root, env=self.env,
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, status, r.stderr)
        return out.read_text().splitlines() if out.exists() else []

    def test_build_and_serve_select_the_same_sampler(self):
        for name, suffix in (("protected", "-protected"), ("saved", "")):
            with self.subTest(sampler=name):
                args = ["--sampler", name] if suffix else []
                build = self.kit("build", *args)
                self.assertIn(f"-DRHYOLITE_SAMPLER={name}", build)
                binary = self.root / "bin" / f"rhyolite{suffix}"
                self.assertFalse(binary.is_symlink())     # the build's own output, never replaced by the kit
                launch = self.kit("rhyolite-serve", "--model", "m.rhyolite", *args)
                self.assertEqual(launch[:3], [str(binary), "serve", "m.rhyolite"])
                self.assertNotIn("--reasoning-history", launch)
                profile = self.root / "profiles" / f"learned{suffix}.prof"
                self.assertEqual(launch[launch.index("--expert-profile-save") + 1], str(profile))
                self.assertEqual(profile.read_text(), "seed")
                profile.write_text(name)

    def test_explicit_sampler_selects_its_binary_and_passes_options_through(self):
        self.env["RHYOLITE_BIN"] = str(self.root / "bin/rhyolite-protected")
        launch = self.kit("rhyolite-serve", "--model", "m.rhyolite", "--sampler", "saved",
                          "--profile", "my profile", "--alias", "local", "--", "--python", "/my python")
        self.assertEqual(launch[0], str(self.root / "bin/rhyolite"))
        self.assertEqual(launch[launch.index("--expert-profile-save") + 1], "my profile")
        self.assertEqual(launch[-4:], ["--python", "/my python", "--alias", "local"])

    def test_a_basalt_pack_and_a_build_from_before_the_rename_still_serve(self):
        (self.root / "m.basalt").touch()
        (self.root / "bin/rhyolite").rename(self.root / "bin/basalt")
        launch = self.kit("rhyolite-serve", "--model", "m.basalt")
        self.assertEqual(launch[:3], [str(self.root / "bin/basalt"), "serve", "m.basalt"])

    def test_missing_experiment_never_runs_saved(self):
        (self.root / "bin/rhyolite-protected").unlink()
        self.assertEqual(self.kit("rhyolite-serve", "--model", "m.rhyolite", "--sampler", "protected", status=1), [])
        for script in ("build", "rhyolite-serve"):
            self.assertEqual(self.kit(script, "--sampler", "unknown", status=2), [])
            self.assertEqual(self.kit(script, "--sampler", "502", status=2), [])     # the 502 law is gone


if __name__ == "__main__":
    unittest.main()
