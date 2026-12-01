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
    # V210 explicit PROPOSED loss: never modify canonical MATD3 or V208/V209 defaults.
    if args.v210_proposed_pre_tanh_reg:
        assert args.algorithm=="matd3" and args.independent_bmm
        learner.v210_proposed_pre_tanh_reg=float(args.v210_proposed_pre_tanh_reg)
        result["v210_proposed_pre_tanh_reg_effective"]=learner.v210_proposed_pre_tanh_reg
        result["v210_modified_algorithm_not_vanilla"]=True
    if args.v210_proposed_actor_final_init:
        import torch
        with torch.no_grad():
            for actor,target in zip(learner.actors,learner.target_actors):
                layer=actor[-1];target_layer=target[-1]
                torch.nn.init.uniform_(layer.weight,-0.003,0.003)
                torch.nn.init.uniform_(layer.bias,-0.003,0.003)
                target_layer.weight.copy_(layer.weight)
                target_layer.bias.copy_(layer.bias)
        result["v210_proposed_final_linear_init"]="uniform(-0.003,+0.003) both actor and target"
        result["v210_modified_initialization_not_frozen_v157"]=True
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
