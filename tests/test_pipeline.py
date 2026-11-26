import copy
import json
import os
import pathlib
import re
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

os.environ["FAKE"] = "1"
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import jsonschema  # noqa: E402

from pipeline import common, narration, qa  # noqa: E402

SB = json.loads((ROOT / "storyboard.json").read_text(encoding="utf-8"))
SCHEMA = json.loads((ROOT / "schema" / "storyboard.schema.json").read_text(encoding="utf-8"))


class Schema(unittest.TestCase):
    def test_storyboard_valid(self):
        jsonschema.validate(SB, SCHEMA)

    def test_missing_reason_rejected(self):
        bad = copy.deepcopy(SB)
        del bad["shots"][0]["reason"]
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(bad, SCHEMA)

    def test_too_few_shots_rejected(self):
        bad = copy.deepcopy(SB)
        bad["shots"] = bad["shots"][:3]
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(bad, SCHEMA)

    def test_character_without_consent_ref_rejected(self):
        bad = copy.deepcopy(SB)
        del bad["characters"][1]["consent_ref"]
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(bad, SCHEMA)


class Cache(unittest.TestCase):
    def test_digest_stable_and_sensitive(self):
        self.assertEqual(common.digest("a", 1), common.digest("a", 1))
        self.assertNotEqual(common.digest("a", 1), common.digest("a", 2))

    def test_second_narration_run_makes_no_new_calls(self):
        sb = common.load_storyboard()
        narration.run(sb)
        n1 = sum(1 for _ in open(common.RUNS, encoding="utf-8"))
        narration.run(sb)
        n2 = sum(1 for _ in open(common.RUNS, encoding="utf-8"))
        self.assertEqual(n1, n2)

    def test_log_rows_have_required_fields(self):
        common.log_run("test", "m", 0.1, shot="s01", seed=1, params={"a": 1})
        row = json.loads(open(common.RUNS, encoding="utf-8").read().strip().splitlines()[-1])
        for k in ("model", "params", "seed", "latency_s", "cost_usd", "list_price_usd", "stage"):
            self.assertIn(k, row)


class Retries(unittest.TestCase):
    def test_post_json_retries_503_then_succeeds(self):
        class H(BaseHTTPRequestHandler):
            calls = 0

            def do_POST(self):
                H.calls += 1
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                if H.calls < 3:
                    self.send_response(503)
                    self.end_headers()
                    return
                body = b'{"ok": true}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        with mock.patch("pipeline.common.time.sleep"):
            r = common.post_json(f"http://127.0.0.1:{srv.server_port}/", {}, {})
        srv.shutdown()
        self.assertEqual(r, {"ok": True})
        self.assertEqual(H.calls, 3)


class KleinAndWan(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pipeline import keyframes, shots
        self.kf, self.sh = keyframes, shots
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        (self.tmp / "refs").mkdir()
        (self.tmp / "out" / "keyframes").mkdir(parents=True)
        (self.tmp / "out" / "clips").mkdir(parents=True)
        self.patches = [mock.patch.object(keyframes, "REFS_DIR", self.tmp / "refs"),
                        mock.patch.object(keyframes, "OUT", self.tmp / "out"),
                        mock.patch.object(shots, "OUT", self.tmp / "out")]
        for p in self.patches:
            p.start()
        self.sb = copy.deepcopy(common.load_storyboard())
        # hermetic: ignore whatever photos, refs and default backend the real storyboard has
        self.sb["meta"].pop("keyframe_model", None)
        for c in self.sb["characters"]:
            c.pop("reference_photos", None)
        for p in self.sb.get("places", []):
            p.pop("photos", None)
            p.pop("reference_photos", None)
        for s in self.sb["shots"]:
            s["keyframe"].pop("refs", None)
            s["keyframe"].pop("model", None)
        self.sb["characters"][1]["reference_photos"] = ["a.jpg"]
        (self.tmp / "refs" / "a.jpg").write_bytes(b"photo-one")

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def shot(self, sid="s02"):
        return next(s for s in self.sb["shots"] if s["id"] == sid)

    def test_reference_photo_content_changes_cache_key(self):
        k1 = self.kf.key_for(self.sb, self.shot())
        (self.tmp / "refs" / "a.jpg").write_bytes(b"different-photo")
        self.assertNotEqual(k1, self.kf.key_for(self.sb, self.shot()))

    def test_shot_without_that_character_is_unaffected(self):
        self.shot("s05")["keyframe"]["refs"] = []  # a shot that conditions on no reference photo
        k1 = self.kf.key_for(self.sb, self.shot("s05"))
        (self.tmp / "refs" / "a.jpg").write_bytes(b"different-photo")
        self.assertEqual(k1, self.kf.key_for(self.sb, self.shot("s05")))

    def test_missing_reference_photo_raises(self):
        (self.tmp / "refs" / "a.jpg").unlink()
        with self.assertRaises(FileNotFoundError):
            self.kf.ref_files(self.sb, self.shot())

    def test_bundle_contains_only_stale_shots(self):
        from pipeline.common import ManualStep, mark
        with mock.patch.object(self.kf, "FAKE", False), mock.patch.object(self.kf, "consent_gate"):
            for s in self.sb["shots"]:  # real-mode keys, so everything except s02 is fresh
                if s["id"] != "s02":
                    out = self.tmp / "out" / "keyframes" / f"{s['id']}.jpg"
                    out.write_bytes(b"x")
                    mark(out, self.kf.key_for(self.sb, s))
            with self.assertRaises(ManualStep):
                self.kf.run(self.sb)
        job = json.loads((self.tmp / "out" / "klein_job" / "klein_job.json").read_text())
        self.assertEqual([j["id"] for j in job["jobs"]], ["s02"])
        self.assertEqual(len(job["jobs"][0]["refs"]), 1)
        self.assertTrue((self.tmp / "out" / "klein_job" / job["jobs"][0]["refs"][0]).exists())

    def test_place_photo_as_string_with_prefix(self):
        (self.tmp / "refs" / "p.jpg").write_bytes(b"place")
        self.sb["places"] = [{"id": "fili", "description": "cafe", "reference_photos": "refs_private/p.jpg"}]
        self.shot("s06")["keyframe"]["refs"] = ["fili"]
        self.assertEqual(self.kf.ref_files(self.sb, self.shot("s06")), ["p.jpg"])

    def test_backend_default_and_override(self):
        s = self.shot("s02")
        self.assertEqual(self.kf.backend(self.sb, s), "flux-2-klein")
        self.sb["meta"]["keyframe_model"] = "flux-2-klein-cf"
        self.assertEqual(self.kf.backend(self.sb, s), "flux-2-klein-cf")
        s["keyframe"]["model"] = "flux-1-schnell"
        self.assertEqual(self.kf.backend(self.sb, s), "flux-1-schnell")

    def test_cf_klein_falls_back_to_text_only_when_refs_rejected(self):
        import base64
        for s in self.sb["shots"]:
            s["keyframe"]["model"] = "flux-2-klein-cf"
        img = base64.b64encode(b"IMG").decode()
        calls = []

        def fake_post(url, fields, files, headers, **kw):
            calls.append(len(files))
            if files:
                raise RuntimeError("HTTP 400: unknown field input_image_0")
            return {"result": {"image": img}}

        env = {"CF_ACCOUNT_ID": "a", "CF_API_TOKEN": "t"}
        with mock.patch.object(self.kf, "FAKE", False), mock.patch.object(self.kf, "consent_gate"), \
                mock.patch.object(self.kf, "post_multipart", fake_post), mock.patch.dict(os.environ, env):
            self.kf.run(self.sb)
        kdir = self.tmp / "out" / "keyframes"
        info = json.loads((kdir / "s02.jpg.info.json").read_text())
        self.assertEqual((info["refs_requested"], info["refs_used"]), (1, 0))
        self.assertTrue((kdir / "s02.jpg").exists())
        self.assertIn(1, calls)  # it tried with the photo first, then retried without

    def test_clip_freshness(self):
        s = self.shot()
        (self.tmp / "out" / "keyframes" / "s02.jpg").write_bytes(b"kf")
        clip = self.tmp / "out" / "clips" / "s02.mp4"
        self.assertFalse(self.sh.clip_ok(s))               # no clip
        clip.write_bytes(b"clip")
        self.assertTrue(self.sh.clip_ok(s))                # placed by hand, trusted
        common.mark(clip, self.sh.wan_key(s))
        self.assertTrue(self.sh.clip_ok(s))                # stamped and current
        (self.tmp / "out" / "keyframes" / "s02.jpg").write_bytes(b"new keyframe")
        self.assertFalse(self.sh.clip_ok(s))               # keyframe changed: clip is stale


class KaggleAuto(unittest.TestCase):
    def _run(self, status_text):
        import tempfile
        from pipeline import kaggle_run
        tmp = pathlib.Path(tempfile.mkdtemp())
        bundle = tmp / "bundle"
        bundle.mkdir()
        (bundle / "klein_job.json").write_text("{}")
        calls, seen = [], {}

        def fake_run(cmd, **kw):
            calls.append(cmd)
            p = pathlib.Path(cmd[cmd.index("-p") + 1]) if "-p" in cmd else None
            if cmd[1:3] == ["kernels", "push"]:
                seen["meta"] = json.loads((p / "kernel-metadata.json").read_text())
                seen["script"] = (p / "run.py").read_text()
            if cmd[1:3] == ["kernels", "output"]:
                (p / "keyframes").mkdir(parents=True, exist_ok=True)
                (p / "keyframes" / "s01.jpg").write_bytes(b"img")
            out = status_text if cmd[1:3] == ["kernels", "status"] else "ready"
            return mock.Mock(returncode=0, stdout=out, stderr="")

        with mock.patch.object(kaggle_run.subprocess, "run", fake_run), \
                mock.patch.dict(os.environ, {"KAGGLE_USERNAME": "tester"}), \
                mock.patch.object(kaggle_run, "FAKE", False), \
                mock.patch.object(kaggle_run, "OUT", tmp / "out"), \
                mock.patch.object(kaggle_run.shutil, "which", lambda n: "/usr/bin/kaggle"), \
                mock.patch.object(kaggle_run.time, "sleep"):
            try:
                kaggle_run.run("klein", bundle, env={"PROBE": "1"})
            finally:
                self.calls, self.seen, self.out = calls, seen, tmp / "out"

    def test_sequence_metadata_and_download(self):
        self._run("has status KernelWorkerStatus.COMPLETE")
        order = [tuple(c[1:3]) for c in self.calls]
        want = [("datasets", "version"), ("datasets", "status"), ("kernels", "push"),
                ("kernels", "status"), ("kernels", "output")]
        idx = [order.index(w) for w in want]
        self.assertEqual(idx, sorted(idx))
        m = self.seen["meta"]
        self.assertTrue(m["enable_gpu"] and m["is_private"] and m["enable_internet"])
        self.assertEqual(m["dataset_sources"], ["tester/heritage-klein-keyframes"])
        self.assertIn("os.environ['PROBE'] = '1'", self.seen["script"])
        self.assertTrue((self.out / "keyframes" / "s01.jpg").exists())

    def test_failed_kernel_raises(self):
        with self.assertRaises(RuntimeError):
            self._run("has status KernelWorkerStatus.ERROR")


class Multipart(unittest.TestCase):
    def test_body_has_fields_and_files(self):
        body, ctype = common.multipart_body({"prompt": "hi"}, {"input_image_0": ("a.jpg", b"JPEGDATA", "image/jpeg")})
        self.assertIn("multipart/form-data; boundary=", ctype)
        self.assertIn(b'name="prompt"', body)
        self.assertIn(b'name="input_image_0"; filename="a.jpg"', body)
        self.assertIn(b"JPEGDATA", body)
        self.assertTrue(body.rstrip().endswith(b"--"))


class Qa(unittest.TestCase):
    def test_cer(self):
        self.assertEqual(qa.cer("ሰላም ነው", "ሰላም ነው"), 0.0)
        self.assertGreater(qa.cer("ሰላም ነው", "ሰላም"), 0.0)


class Secrets(unittest.TestCase):
    def test_no_keys_in_repo(self):
        pat = re.compile(r"AIza[0-9A-Za-z_\-]{30,}|cfut_[A-Za-z0-9]{20,}")
        for p in ROOT.rglob("*"):
            if p.is_file() and p.suffix in {".py", ".md", ".json", ".txt", ".yml", ".example", ".sh"} \
                    and ".git" not in p.parts and "outputs" not in p.parts:
                self.assertIsNone(pat.search(p.read_text(encoding="utf-8", errors="ignore")), str(p))


class TrimTail(unittest.TestCase):
    def _sine(self, secs):
        import math, struct
        return b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 200 * i / narration.RATE)))
                        for i in range(int(secs * narration.RATE)))

    def test_drops_crackle_after_gap_and_keeps_speech(self):
        import random, struct
        random.seed(1)
        speech = self._sine(1.0)
        junk = bytes(int(0.3 * narration.RATE) * 2) + b"".join(
            struct.pack("<h", random.randint(-1500, 1500)) for _ in range(int(0.08 * narration.RATE)))
        out = narration.trim_tail(speech + junk)
        self.assertLess(len(out), len(speech) + int(0.2 * narration.RATE) * 2)
        self.assertEqual(out[:len(speech)], speech)
        self.assertEqual(narration.trim_tail(out), out)  # idempotent

    def test_clean_clip_unchanged(self):
        speech = self._sine(1.0)
        self.assertEqual(narration.trim_tail(speech), speech)


if __name__ == "__main__":
    unittest.main()
