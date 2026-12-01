"""Explicit hyperparameter-only MATD3 ablation. The canonical algorithm is untouched.

All requested variants must be fresh, constant-LR runs; failures are fail-closed.
No code path alters critic LR, actor loss, network architecture or safety shield.
"""

def apply_config(cfg,args,hp,result):
    result["v209_actor_lr_requested"]=args.v209_matd3_actor_lr
    result["v209_policy_delay_requested"]=args.v209_matd3_policy_delay
    if args.v209_matd3_policy_delay is not None:
        assert args.algorithm=="matd3"
        cfg.matd3.policy_delay=int(args.v209_matd3_policy_delay)
        return cfg.matd3
    return hp


def apply_learner(learner,args,hp,result):
    if args.v209_matd3_actor_lr is not None:
        assert learner is not None and args.algorithm=="matd3"
        for opt in learner.actor_opts:
            for pg in opt.param_groups:pg["lr"]=float(args.v209_matd3_actor_lr)
        result["v209_actor_lr_effective"]=sorted({float(pg["lr"]) for opt in learner.actor_opts for pg in opt.param_groups})
        result["v209_critic_lr_effective"]=sorted({float(pg["lr"]) for opt in learner.critic_opts for pg in opt.param_groups})
        assert result["v209_actor_lr_effective"]==[float(args.v209_matd3_actor_lr)]
        assert result["v209_critic_lr_effective"]==[float(hp.learning_rate)]
    if args.v209_matd3_policy_delay is not None:
        assert learner is not None and learner.policy_delay==args.v209_matd3_policy_delay
        result["v209_policy_delay_effective"]=learner.policy_delay
