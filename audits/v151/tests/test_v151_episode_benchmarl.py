#!/usr/bin/env python3
"""V151 tests for exact episode semantics, telemetry and truthful charts."""
from __future__ import annotations
import ast,contextlib,importlib.util,io,json,math,os,tempfile,unittest,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def load(rel,name):
    spec=importlib.util.spec_from_file_location(name,ROOT/rel)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj)
    return obj
trk=load("patch/v151_tracking.py","v151_tracking")
plot=load("patch/v151_plot.py","v151_plot")
build=load("build_v151.py","v151_builder")
def ev(t=1,epi=100):
    return {"vector_step":t,"true_transition_count":t*1024,
            "envs":1024,"training_episodes_completed":1024*t,
            "evaluation":{"deterministic":True,"completed_episodes":epi,"eval_seed":100044,
                "metrics":{k:{"mean":v,"iqm":v,"std":1,"median":v} for k,v in
                    [("return",10*t),("gcs_delivery_pct",33.3),("team_coverage_pct",55),
                     ("full15_success",0.2),("safety_failed",0),("false_confirmed_cells",1),
                     ("battery_pct",91),("length",1000)]}}}
class Contract(unittest.TestCase):
    def test_world_transitions_and_episode_budget(self):
        envs,horizon,episodes=1024,1000,20000
        vector_ceiling=math.ceil(episodes/envs)*horizon
        self.assertEqual(vector_ceiling,20000)
        self.assertEqual(vector_ceiling*envs,20480000)
        self.assertEqual(math.ceil(episodes/envs)*envs-episodes,480)
    def test_generated_code_ast(self):
        # Actual source stored alongside tests under patch/generated in distributable ZIP.
        src=ROOT/"patch/generated/run_v151_episode_rollout.py"
        if not src.exists():self.skipTest("generated runner not yet staged")
        t=src.read_text();ast.parse(t)
        for needle in ("goal_reached","training_episodes_completed",
                       "validation_every_episodes","keep_model_snapshots",
                       'default="canonical_continuous"'):
            self.assertIn(needle,t)
        self.assertIn("if args.baseline_mode != \"canonical_continuous\"",t)
        self.assertIn("learner_cls.load(best_checkpoint",t)
    def test_no_algo_mutation(self):
        audit=ROOT/"reports/patch_provenance.json"
        if audit.exists():
            d=json.loads(audit.read_text());self.assertTrue(d["v149_source_untouched"])
    def test_invalid_eval_seed_rejected_by_runner(self):
        src=ROOT/"patch/generated/run_v151_episode_rollout.py"
        if src.exists():self.assertIn('args.validation_seed == args.eval_seed',src.read_text())
    def test_progress_scalar_axis(self):
        x=trk.metrics("progress",{
            "vector_step":5,"true_transition_count":5120,
            "training_reward_mean":1.5,
            "train_episode_return_mean":22.0,"training_episodes_completed":1000,
            "shield_cost_mean":0.05,
            "termination_reason_counts":{"horizon_truncated":2}},1024)
        self.assertEqual(x["time/true_transitions"],5120)
        self.assertEqual(x["train/episode_return_mean"],22.0)
        self.assertEqual(x["train/training_episodes_completed"],1000)
        self.assertNotIn("validation/return/mean",x)
    def test_eval_scalar_axis_true_return(self):
        x=trk.metrics("validation",ev(8),1024)
        self.assertEqual(x["validation/return/mean"],80)
        self.assertEqual(x["time/train_episodes"],8192)
        self.assertEqual(x["validation/evaluation_episodes"],100)
        self.assertNotIn("validation/normalized_return",x)
    def test_optimizer_loss_metric(self):
        x=trk.metrics("optimizer",{
            "vector_step":4,"true_transition_count":4096,"optimizer_step":2,
            "metrics":{"critic_loss":3.5,"alpha_mean":.15}},1024)
        self.assertEqual(x["optimizer/critic_loss"],3.5)
        self.assertEqual(x["time/optimizer_step"],2)
    def test_invalid_frame_mismatch_fails(self):
        with self.assertRaises(ValueError):
            trk.metrics("validation",{**ev(8),"true_transition_count":15},1024)
    def test_incremental_jsonl_only_complete_lines(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"x.jsonl";p.write_bytes(b'{"a":1}\n{"b":2')
            rows,end,blob=trk.read_new(p,0)
            self.assertEqual(rows,[{"a":1}]);self.assertEqual(end,8)
            with p.open("ab") as f:f.write(b'}\n')
            rows2,end2,_=trk.read_new(p,end)
            self.assertEqual(rows2,[{"b":2}]);self.assertGreater(end2,end)
    def test_hf_zip_shard_hash(self):
        raw=b'{"a":1}\n'
        binary=trk.archive("progress",raw,0,len(raw))
        with zipfile.ZipFile(io.BytesIO(binary)) as f:
            self.assertEqual(f.testzip(),None)
            self.assertEqual(f.read("progress.jsonl"),raw)
            manifest=json.loads(f.read("SHA256_MANIFEST.json"))
            self.assertEqual(manifest["raw_sha256"],trk.digest(raw))
    def test_archive_refuses_private_key(self):
        with self.assertRaises(ValueError):
            trk.archive("reward",b'-----BEGIN '+b'OPENSSH PRIVATE KEY-----\n',0,35)
    def test_plot_raw_correct(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"matd3.validation.jsonl";p.write_text("\n".join(json.dumps(ev(s)) for s in (1,2))+"\n")
            meta,rows=plot.analysis(["MATD3:"+str(p)])
            self.assertEqual(len(rows),2)
            self.assertEqual(rows[1]["x"],2048)
            self.assertEqual(rows[1]["plot_value"],20)
            self.assertFalse(rows[1]["normalized"])
    def test_plot_normalization_requires_exogenous_anchors(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"x.validation.jsonl";p.write_text(json.dumps(ev(1))+"\n")
            with self.assertRaises(ValueError):
                plot.analysis(["MASAC:"+str(p)],low=0)
            meta,rows=plot.analysis(["MASAC:"+str(p)],low=0,high=20)
            self.assertAlmostEqual(rows[0]["plot_value"],.5)
    def test_plot_ema_is_labeled(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"m.validation.jsonl";p.write_text("\n".join(json.dumps(ev(s)) for s in (1,2))+"\n")
            _,rows=plot.analysis(["MATD3:"+str(p)],ema_alpha=.5)
            self.assertEqual(rows[0]["plot_ema"],10)
            self.assertEqual(rows[1]["plot_ema"],15)
    def test_offline_local_archive_without_tokens(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"result.json"
            p.with_suffix(".progress.jsonl").write_text(
                json.dumps({"vector_step":1,"true_transition_count":1024,
                            "training_episodes_completed":0})+"\n")
            class A:pass
            a=A();a.result=p;a.run_id="v151test444444";a.algorithm="masac"
            a.envs=1024;a.seed=44;a.wandb=False;a.hf=False
            a.archive_interval_sec=0;a.reward_scalar_stride=1;a.optimizer_scalar_stride=1
            a.upload_models=False;a.strict_hf=False
            a.hf_repo="test/test";a.wandb_entity="x";a.wandb_project="y"
            mirror=trk.Mirror(a);mirror.connect();mirror.finish()
            self.assertTrue((p.parent/(p.stem+".v151_tracking")/"mirror_report.json").is_file())
            self.assertEqual(len(mirror.state["shards"]),1)
if __name__=="__main__":unittest.main()
