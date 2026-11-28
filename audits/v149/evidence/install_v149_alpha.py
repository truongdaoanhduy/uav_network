from pathlib import Path
root=Path('/home/aduy/Documents/NCKH/UAV_V149_FULL_SOURCE_GATE_HARDENED_20261129/source')
src=root/'uav_network/algorithms/baselines/v147_masked_continuous.py'
dst=root/'uav_network/algorithms/baselines/v149_masked_continuous.py'
if dst.exists():raise RuntimeError('Refuse overwrite V149 masked')
s=src.read_text()
def sub(s,old,new,name):
 if s.count(old)!=1:raise ValueError(f'anchor {name} expected once, got {s.count(old)}')
 return s.replace(old,new)
s=sub(s,'from __future__ import annotations\n','from __future__ import annotations\nfrom uav_network.algorithms.baselines.v149_per_coordinate_adam import PerCoordinateAdam\n','import')
pre,post=s.split('class CanonicalContinuousMASAC:',1)
post=sub(post,'self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=a.learning_rate)',
       'self.alpha_opt = PerCoordinateAdam([self.log_alpha], lr=a.learning_rate)','optimizer')
post=sub(post,'"format": "v87_canonical_continuous_masac",',
       '"format": "v149_masked_per_coordinate_adam_masac",','format')
post=sub(post,'ckpt = torch.load(path, map_location=device, weights_only=True)',
       'ckpt = torch.load(path, map_location=device, weights_only=True)\n        if ckpt.get("format") != "v149_masked_per_coordinate_adam_masac":\n            raise ValueError("V149 mask-alpha checkpoint only; refuse shared-Adam resume")','load fail closed')
alpha_a=post.index('        if alpha_terms:\n')
alpha_b=post.index('\n\n        with torch.no_grad():\n            for src, dst',alpha_a)
post=post[:alpha_a]+'''        if alpha_terms:
            self.alpha_opt.zero_grad(set_to_none=True)
            torch.stack(alpha_terms).sum().backward()
            active_mask = torch.as_tensor([c>0.0 for c in alpha_counts],
                                          device=self.device,dtype=torch.bool)
            # Each UAV has independent (m,v,t) even though log_alpha is a vector leaf.
            # Unlike V147, do NOT zero exp_avg and do NOT advance inactive timesteps.
            self.alpha_opt.step(alive_mask=active_mask)
''' + post[alpha_b:]
dst.write_text(pre+'class CanonicalContinuousMASAC:'+post)
compile(dst.read_text(),str(dst),'exec')
print('CREATED',dst, 'SOURCE_LINES',len(dst.read_text().splitlines()))
