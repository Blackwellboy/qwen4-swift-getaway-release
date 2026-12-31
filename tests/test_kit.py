#!/usr/bin/env python3
"""Checks of the kit without a Spark, a download or a GPU: python3 tests/test_kit.py
Stand-ins replace hf, docker, make and uname. A real install on a Spark is a separate step."""
import hashlib, json, os, re, shutil, struct, subprocess, sys, tempfile, unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "tools"))
import apply_edit


def tensors(path, items):
    head, blob = {}, b""
    for name, data in items.items():
        head[name] = {"dtype": "BF16", "shape": [len(data) // 2], "data_offsets": [len(blob), len(blob) + len(data)]}
        blob += data
    raw = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + blob)


def checkpoint(d, prefix="model.language_model."):
    d.mkdir(parents=True, exist_ok=True)
    tensors(d / "model-1.safetensors", {f"{prefix}layers.0.a": b"\1" * 64, "other": b"\7" * 32})
    tensors(d / "model-2.safetensors", {f"{prefix}layers.1.a": b"\2" * 64})
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        f"{prefix}layers.0.a": "model-1.safetensors", "other": "model-1.safetensors", f"{prefix}layers.1.a": "model-2.safetensors"}}))


def edit(path, size=64):
    tensors(path, {"model.layers.0.a": b"\x11" * size, "model.layers.1.a": b"\x22" * size})


class Edit(unittest.TestCase):
    def setUp(self):
        self.t = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, self.t)
        checkpoint(self.t / "m"); edit(self.t / "e")

    def run_it(self, **k): return apply_edit.run(self.t / "m", self.t / "e", count=2, **k)

    def test_writes_only_the_edit(self):
        size = (self.t / "m/model-1.safetensors").stat().st_size
        with self.assertRaises(ValueError): self.run_it(verify=True)
        self.assertEqual(self.run_it(), (2, 2))
        raw = (self.t / "m/model-1.safetensors").read_bytes()
        self.assertEqual(len(raw), size)
        self.assertTrue(raw.endswith(b"\x11" * 64 + b"\7" * 32))
        self.assertEqual(self.run_it(verify=True), (2, 0))
        self.assertEqual(self.run_it(), (2, 0))

    def test_wrong_size_writes_nothing(self):
        edit(self.t / "e", 62); before = (self.t / "m/model-1.safetensors").read_bytes()
        with self.assertRaises(ValueError): self.run_it()
        self.assertEqual(before, (self.t / "m/model-1.safetensors").read_bytes())

    def test_refuses_links(self):
        p = self.t / "m/model-2.safetensors"; os.link(p, self.t / "cache")
        with self.assertRaises(ValueError): self.run_it()

    def test_count(self):
        with self.assertRaises(ValueError): apply_edit.run(self.t / "m", self.t / "e")


HF = '''#!/usr/bin/env python3
import os, shutil, sys
a = sys.argv[2:]; repo = a[0]; dest = a[a.index("--local-dir") + 1]; files = a[1:a.index("--revision")]
open(os.environ["LOG"], "a").write("hf " + repo + "\\n")
for f in files or os.listdir(os.environ["STORE"] + "/model"):
    s = os.environ["STORE"] + ("/files/" if files else "/model/") + f
    os.makedirs(os.path.dirname(dest + "/" + f), exist_ok=True); shutil.copy(s, dest + "/" + f)
'''
DOCKER = '''#!/bin/bash
echo "docker $*" >> $LOG
case "$1 $2" in
 "image inspect") exit 0;;
 "container inspect") [ -e $STATE/$3 ];;
 "rm -f") rm -f $STATE/$3;;
 "inspect -f") case "$3" in *Mounts*) cat $STATE/mount 2>/dev/null;; *) cat $STATE/args;; esac;;
esac
'''


class Kit(unittest.TestCase):
    def setUp(self):
        self.t = t = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, t)
        for d in ("bin", "state", "store/files", "kit"): (t / d).mkdir(parents=True)
        shutil.copytree(HERE / "tools", t / "kit/tools"); (t / "kit/patches").mkdir()
        up = t / "up"; (up / "scripts").mkdir(parents=True)
        side = {"a.bin": b"a" * 9, "x_osaq10.bin": b"b", "y_mip1.bin": b"c"}
        (up / "SHA256SUMS.sidecars").write_text("".join(f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k, v in side.items()))
        (up / "file").write_text("old\n")
        (up / "scripts/start_aldrise_v8.sh").write_text('mkdir -p "$STATE"; touch "$STATE/swift_getaway_engine" "$STATE/swift_getaway_http"\necho "$MODEL_DIR $QUANT_CAL $PORT $HOST"; echo "fast=$FASTBOOT_DIR" >> $LOG\n')
        def git(*a): return subprocess.run(["git", "-C", str(up), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True, text=True).stdout.strip()
        git("init", "-q"); git("add", "-A"); git("commit", "-qm", "x"); rev = git("rev-parse", "HEAD")
        (up / "file").write_text("new\n"); (t / "kit/patches/swift-getaway-v8.3.2.patch").write_text(git("diff") + "\n")
        git("add", "-A"); tree = git("write-tree"); git("reset", "-q", "--hard")
        sums = subprocess.run("sha256sum *.patch > SHA256SUMS", shell=True, cwd=t / "kit/patches", check=True)
        checkpoint(t / "store/model"); f = t / "store/files"
        edit(f / "swiftsb-attn.safetensors"); (f / "q4_dense_qtip_swiftsb_tp1.bin").write_bytes(b"dense")
        for k, v in side.items(): (f / k).write_bytes(v)
        text = (HERE / "swift.sh").read_text()
        for name, value in dict(ENGINE_URL=up, ENGINE_REV=rev, ENGINE_TREE=tree, EDIT_SHA=self.sha(f / "swiftsb-attn.safetensors"),
                                DENSE_SHA=self.sha(f / "q4_dense_qtip_swiftsb_tp1.bin")).items():
            text, n = re.subn(rf"(?m)\b{name}=\S+", f"{name}={value}", text, count=1); assert n == 1, name
        text = text.replace("seq 90", "seq 1").replace("-ge 88", "-ge 0").replace("-lt 20 ", "-lt 0 ").replace("-lt 120 ", "-lt 0 ")
        (t / "kit/swift.sh").write_text(text)
        p = t / "kit/tools/apply_edit.py"; p.write_text(p.read_text().replace("count=130", "count=2"))
        nv = t / "cuda/bin/nvcc"; nv.parent.mkdir(parents=True)
        for path, body in {nv: "#!/bin/bash\necho 'Cuda compilation tools, release 13.0, V13.0'\n", t / "bin/hf": HF, t / "bin/docker": DOCKER,
                           t / "bin/uname": "#!/bin/bash\necho aarch64\n",
                           t / "bin/make": '#!/bin/bash\necho make >> $LOG; mkdir -p $2/build; echo e > $2/build/q4_engine; chmod +x $2/build/q4_engine; echo l > $2/build/libdual_sam_v2.so\n'}.items():
            path.write_text(body); path.chmod(0o755)
        (t / "state/args").write_text("--dense-qtip /cal/q4_dense_qtip_swiftsb_tp1.bin --x\n")
        self.env = dict(os.environ, PATH=f"{t}/bin:{os.environ['PATH']}", LOG=str(t / "log"), STORE=str(t / "store"), STATE=str(t / "state"),
                        CUDA_HOME=str(t / "cuda"), SWIFT_HOME=str(t / "home"), PORT="28999")

    @staticmethod
    def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

    def sw(self, *a, ok=True):
        r = subprocess.run(["bash", str(self.t / "kit/swift.sh"), *a], env=self.env, capture_output=True, text=True)
        self.assertEqual(r.returncode == 0, ok, r.stdout + r.stderr); return r.stdout + r.stderr

    def test_install_start_stop(self):
        self.sw("start", ok=False)
        self.assertIn("installed", self.sw("install"))
        self.assertFalse((self.t / "home/sidecars/x_osaq10.bin").exists())
        self.assertEqual((self.t / "home/engine/file").read_text(), "new\n")
        first = (self.t / "log").read_text(); self.sw("install")
        self.assertEqual((self.t / "log").read_text().count("hf "), first.count("hf "), "a second install must download nothing")
        self.assertIn("ready", self.sw("start"))
        self.assertIn("already there", self.sw("start", ok=False))
        self.sw("stop"); self.assertFalse((self.t / "state/swift_getaway_engine").exists())
        self.assertIn("ready", self.sw("start"))

    def test_ready_made_weights(self):
        self.sw("install"); fast = self.t / "home/fastboot"
        def start(free, said, asked, **env):
            (self.t / "bin/df").write_text(f"#!/bin/bash\nprintf 'x\\na b c {free}\\n'\n"); (self.t / "bin/df").chmod(0o755)
            before = dict(self.env); self.env.update(env); out = self.sw("start"); self.env = before
            self.assertEqual("first start" in out, said == "first", out); self.assertEqual("not kept" in out, said == "full", out)
            self.assertIn(asked, (self.t / "log").read_text()); self.sw("stop"); (self.t / "log").write_text("")
        start(52, "first", f"fast={fast}\n")
        start(51, "full", "fast=\n")
        (fast / "weights.pack").write_text("x")
        start(1, "", f"fast={fast}\n")
        start(500, "", "fast=\n", FAST_START="0")

    def test_update_from_the_earlier_release(self):
        kit = self.t / "kit/swift.sh"; new = kit.read_text(); patch = self.t / "kit/patches/swift-getaway-v8.3.2.patch"
        self.sw("install"); old = re.search(r"\nENGINE_TREE=(\S+)", new)[1]
        # the next release: another patch, and the tree of this one is a known earlier one
        src = self.t / "home/engine"; (src / "file").write_text("newer\n"); g = lambda *a: subprocess.run(["git", "-C", str(src), *a], check=True, capture_output=True, text=True).stdout
        g("add", "file"); tree = g("write-tree").strip(); text = g("diff", "--cached", "HEAD"); (src / "file").write_text("new\n"); g("add", "file")
        patch.write_text(text); subprocess.run("sha256sum *.patch > SHA256SUMS", shell=True, cwd=patch.parent, check=True)
        kit.write_text(re.sub(r'OLD_TREES="[^"]*"', f'OLD_TREES="x {old}"', new.replace(f"ENGINE_TREE={old}", f"ENGINE_TREE={tree}")))
        self.assertIn("run ./swift.sh install", self.sw("start", ok=False))   # never the old engine under the new kit
        (self.t / "state/swift_getaway_engine").touch(); self.assertIn("stop first", self.sw("install", ok=False)); self.sw("stop")
        self.assertEqual((src / "file").read_text(), "new\n"); hf = (self.t / "log").read_text().count("hf ")
        self.assertIn("updating", self.sw("install")); self.assertEqual((src / "file").read_text(), "newer\n")
        self.assertEqual((self.t / f"home/engine-{old[:8]}/file").read_text(), "new\n"); self.assertEqual((self.t / "log").read_text().count("hf "), hf, "an update must not download the weights again")
        self.assertIn("ready", self.sw("start")); self.sw("stop"); self.assertNotIn("updating", self.sw("install"))
        (src / "file").write_text("somebody's own change\n"); self.assertIn("move", self.sw("install", ok=False)); self.assertEqual((src / "file").read_text(), "somebody's own change\n")

    def test_wrong_dense_file_never_starts(self):
        self.sw("install"); (self.t / "home/sidecars/q4_dense_qtip_swiftsb_tp1.bin").write_bytes(b"stock")
        self.sw("start", ok=False); self.sw("verify", ok=False)

    def test_engine_without_the_edit_is_stopped(self):
        self.sw("install"); (self.t / "state/args").write_text("--dense-qtip /cal/q4_dense_qtip_allk7_tp1.bin --x\n")
        self.assertIn("did not get", self.sw("start", ok=False))
        self.assertFalse((self.t / "state/swift_getaway_engine").exists())

    def test_interrupted_edit_is_repaired(self):
        self.sw("install"); p = self.t / "home/model/model-1.safetensors"; raw = p.read_bytes()
        p.write_bytes(raw.replace(b"\x11" * 64, b"\x11" * 30 + b"\1" * 34))
        self.sw("verify", ok=False); self.sw("install"); self.assertEqual(p.read_bytes(), raw)

    def test_changed_source_is_refused(self):
        self.sw("install"); (self.t / "home/engine/file").write_text("x"); self.sw("verify", ok=False)


if __name__ == "__main__":
    unittest.main()
