from pathlib import Path
root=Path('/home/aduy/Documents/NCKH/UAV_V149_FULL_SOURCE_GATE_HARDENED_20261129/source')
src=root/'scripts/gpu/run_v147_audited_rollout.py'
dst=root/'scripts/gpu/run_v149_audited_rollout.py'
if dst.exists():raise ValueError('Refuse overwrite runner')
s=src.read_text()
def once(a,b,label):
 global s
 if s.count(a)!=1:raise ValueError(label+': anchor count '+str(s.count(a)))
 s=s.replace(a,b)
once('    parser.add_argument("--v147-inactive-agent-mask", action="store_true", help="Experimental opt-in masked actor; frozen canonical untouched")',
'''    parser.add_argument("--v147-inactive-agent-mask", action="store_true", help="Prior V147 mask variant, for comparison only")
    parser.add_argument("--v149-per-agent-alpha", action="store_true",
                        help="Experimental V149 MASAC variant with true per-UAV Adam bias correction")''','flag')
once('    if args.v147_inactive_agent_mask and args.baseline_mode != "canonical_continuous":',
'''    if args.v149_per_agent_alpha:
        if args.algorithm != "masac" or args.baseline_mode != "canonical_continuous" or args.v147_inactive_agent_mask:
            parser.error("V149 alpha masking is opt-in MASAC/canonical only; cannot combine V147 variant")
    if args.v147_inactive_agent_mask and args.baseline_mode != "canonical_continuous":''','guard')
once('            if args.v147_inactive_agent_mask:\n',
'''            if args.v149_per_agent_alpha:
                from uav_network.algorithms.baselines.v149_masked_continuous import CanonicalContinuousMASAC as MaskedMASACV149
                learner_cls = MaskedMASACV149
            elif args.v147_inactive_agent_mask:
''','model select')
once('                        ("v147_masked_continuous.py" if args.v147_inactive_agent_mask else "canonical_continuous.py")',
'''                        ("v149_masked_continuous.py" if args.v149_per_agent_alpha else
                         "v147_masked_continuous.py" if args.v147_inactive_agent_mask else "canonical_continuous.py")''','model identity')
once('        identity.update(v140_replay_device=args.replay_device,',
'''        identity.update(v149_per_agent_alpha=bool(args.v149_per_agent_alpha))
        identity.update(v140_replay_device=args.replay_device,''','identity fail closed')
once('    result["v141_replay_location"]="cpu"','    result["v141_replay_location"]="cpu"') if False else None
dst.write_text(s)
compile(s,str(dst),'exec')
print('V149_RUNNER_WRITTEN',dst)
