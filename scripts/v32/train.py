"""Train a matched π0.5 baseline or complete F with cached original LIBERO data."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import pyarrow  # noqa: F401
from flax import nnx, traverse_util
from flax.nnx.bridge import variables as bridge_variables
import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
from openpi.models import gemma, model as openpi_model
from openpi.models.pi0 import make_attn_mask
from openpi.training import config, optimizer

from adapters import adapter_parameters
from data import Collator, TrainingSplit
from model import (drf_loss_from_selected, pair_mask, prefix_geometry, preprocess_rgbd_observation, v32_gemma)


def setup(project, spec, group, seed, scales):
    checkpoint = project/"models/pi05_base/params"
    base = spec.load(openpi_model.restore_params(checkpoint,dtype=jnp.bfloat16))
    base.eval()
    variant = replace(spec,paligemma_variant="gemma_2b_lora",action_expert_variant="gemma_300m_lora")
    variants = (variant.paligemma_variant,variant.action_expert_variant)
    bridge = base.PaliGemma.llm
    core_weights = bridge_variables.nnx_attrs_to_linen_vars({k:getattr(bridge,k) for k in bridge.linen_attributes})["params"]
    root_key = jax.random.key(seed)
    trainable = {"adapters":adapter_parameters(variant,jax.random.fold_in(root_key,1))}
    f_mode = group == "F"
    if f_mode:
        implementation,_ = v32_gemma()
        vlm,ae = (implementation.get_config(k) for k in variants)
        llm = implementation.Module(configs=[vlm,ae],embed_dtype=spec.dtype,adarms=True)
        rngs=iter(jax.random.split(jax.random.fold_in(root_key,2),4))
        def weight(shape):
            return .01*jax.random.normal(next(rngs),shape,dtype=jnp.float32)
        trainable["geometry"] = jnp.zeros((3,vlm.width),jnp.float32)
        trainable["drf"] = dict(readout=weight((vlm.num_heads,4)),mean_key=weight((vlm.width,16)),
                                 mean_query=weight((ae.width,4,16)),mean_bias=weight((ae.width,4)),
                                 mean_bias_offset=jnp.zeros(4,jnp.float32))
    else:
        llm=gemma.Module(configs=[gemma.get_config(k) for k in variants],embed_dtype=spec.dtype,adarms=True)
    action_params=nnx.state(base.action_out_proj,nnx.Param)
    out_kernel,out_bias=(action_params[name].value for name in ("kernel","bias"))

    def embed(batch, key, *, probe_tau=None):
        observation,actions,geo=batch
        image_rng,noise_rng,time_rng=jax.random.split(key,3)
        obs=preprocess_rgbd_observation(image_rng,observation,train=True)
        pt,pm,pa=base.embed_prefix(obs)
        noise=jax.random.normal(noise_rng,actions.shape)
        tau=(jax.random.beta(time_rng,1.5,1,actions.shape[:1])*.999+.001 if probe_tau is None
             else jnp.full(actions.shape[:1],probe_tau))
        noisy=tau[:,None,None]*noise + (1-tau[:,None,None])*actions
        st,sm,sa,cond=base.embed_suffix(obs,noisy,tau)
        mask=jnp.concatenate((pm,sm),axis=1)
        pos=jnp.cumsum(mask,axis=1)-1
        attn=make_attn_mask(mask,jnp.concatenate((pa,sa)))
        return (pt,pm,st,cond,pos,attn,noise-actions,tau,geo)

    def loss(weights, train, values):
        pt,pm,st,cond,pos,attn,target,tau,geo=values
        merged={**traverse_util.flatten_dict(weights),**traverse_util.flatten_dict(train["adapters"])}
        variables={"params":traverse_util.unflatten_dict(merged)}
        if f_mode:
            xyz=geo["patch_xyz_m"].reshape(pt.shape[0],512,3)
            valid=geo["patch_valid"].reshape(pt.shape[0],512)
            prefix,available=prefix_geometry(pt,pm,xyz,valid,train["geometry"],scales["xyz_rms_m"])
            pairs=pair_mask(geo["pair_left"],geo["pair_right"],geo["pair_valid"],available)
            keys=geo["drf_keys"]
            (hidden,_),capture=llm.apply(variables,[prefix,st],pos,attn,[None,cond],pairs=pairs,
                                          readout_keys=keys,mutable=["v32"])
            selected=capture["v32"]["layers"]["attn"]["selected"][0][-1]
            point_live = jax.vmap(lambda row,slots:row[slots])(available.reshape(pt.shape[0],512),keys)
            drf=drf_loss_from_selected(selected,*hidden,keys,
                                       geo["drf_point_valid"] & point_live,
                                       geo["action_mask"],geo["drf_target_m"],tau,scales["drf_s0_m"],train["drf"])
            pair_total=pairs[-1].sum()
        else:
            hidden,_=llm.apply(variables,[pt,st],pos,attn,[None,cond])
            drf=jnp.float32(0.)
            pair_total=jnp.int32(0)
        velocity=hidden[1].astype(out_kernel.dtype) @ out_kernel + out_bias
        fm=jnp.mean(jnp.square(velocity-target))
        return fm+.1*drf,dict(fm=fm,drf=drf,pairs=pair_total,active_tau=((tau>=.3)&(tau<=.8)).sum())

    return core_weights,trainable,embed,jax.jit(jax.value_and_grad(loss,argnums=1,has_aux=True))


def verify_args(args):
    if args.mode == "train" and (not args.output or not args.steps or args.steps <= 0):
        raise SystemExit("Training requires --steps and --output")
    if args.mode != "train" and (args.resume or args.steps or args.output):
        raise SystemExit("--resume, --steps and --output are reserved for explicit training")
    if args.batch_size < 1 or args.warmup < 0 or args.save_every < 1:
        raise SystemExit("Invalid batch, warmup or checkpoint interval")
    if args.lr <= 0 or not np.isfinite(args.lr):
        raise SystemExit("Learning rate must be positive and finite")
    if args.probe_index is not None and (args.mode == "train" or args.batch_size != 1):
        raise SystemExit("--probe-index is for one-sample validation")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,required=True)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--group",choices=("pi05","F"),required=True)
    parser.add_argument("--mode",choices=("data-check","dry-run","train"),default="dry-run")
    parser.add_argument("--batch-size",type=int,default=1)
    parser.add_argument("--seed",type=int,default=7)
    parser.add_argument("--steps",type=int,default=None)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--lr",type=float,default=1e-4)
    parser.add_argument("--warmup",type=int,default=100)
    parser.add_argument("--save-every",type=int,default=100)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--probe-index",type=int)
    args=parser.parse_args()
    verify_args(args)
    spec=config.get_config("pi05_libero").model
    data=TrainingSplit(args.manifest)
    collate=Collator(args.project,spec)

    def read(step):
        if args.probe_index is None:
            indices=data.batch_indices(step,args.batch_size,args.seed)
        else:
            if not 0 <= args.probe_index < len(data.samples):
                raise ValueError("Probe index outside training split")
            indices=np.array([args.probe_index])
        rows=[data.example(int(index)) for index in indices]
        return collate(rows,geometry=args.group=="F"),indices.tolist()

    initial,first_ids=read(0)
    print("V32_BATCH",json.dumps(dict(group=args.group,samples=len(data.samples),first_ids=first_ids,
                    action_shape=initial[1].shape,manifest_sha256=data.digest,scales=data.scales)),flush=True)
    if args.mode=="data-check":
        return

    key=jax.random.key(args.seed)
    base,trainable,embed,grad=setup(args.project,spec,args.group,args.seed,data.scales)
    if args.mode=="dry-run":
        (loss,info),grads=grad(base,trainable,embed(initial,jax.random.fold_in(key,0),probe_tau=.55))
        grad_norm=float(optax.global_norm(grads))
        if not np.isfinite(float(loss)) or not np.isfinite(grad_norm) or grad_norm <= 0:
            raise FloatingPointError("Dry run did not produce a finite nonzero gradient")
        print("V32_DRY_RUN",json.dumps(dict(group=args.group,loss=float(loss),gradient_norm=grad_norm,
                    optimizer_updates=0,**{k:float(v) for k,v in info.items()})),flush=True)
        return

    output=args.output.resolve()
    pinned=args.project/"models/pi05_base/params/_METADATA"
    run = dict(group=args.group,manifest_sha256=data.digest,base_metadata_sha256=hashlib.sha256(pinned.read_bytes()).hexdigest(),
               batch_size=args.batch_size,seed=args.seed,steps=args.steps,learning_rate=args.lr,warmup=args.warmup,
               checkpoint_every=args.save_every)
    tx=optimizer.create_optimizer(optimizer.AdamW(),optimizer.CosineDecaySchedule(
                warmup_steps=min(args.warmup,args.steps-1),peak_lr=args.lr,decay_steps=args.steps,decay_lr=.1*args.lr))
    with ocp.StandardCheckpointer() as checkpointer:
        state=tx.init(trainable)
        start=0
        if args.resume:
            if json.loads((output/"run.json").read_text()) != run:
                raise ValueError("Resume configuration differs from the original run")
            steps=[p for p in output.glob("step_*") if p.is_dir() and p.name[5:].isdigit()]
            checkpoint=max(steps,key=lambda p:int(p.name[5:]))
            start=int(checkpoint.name[5:])
            restored=checkpointer.restore(checkpoint,{"trainable":trainable,"optimizer":state})
            trainable,state=restored["trainable"],restored["optimizer"]
            log_path=output/"metrics.jsonl"
            if log_path.exists():
                lines=[]
                for line in log_path.read_text().splitlines():
                    try:
                        metric=json.loads(line)
                    except json.JSONDecodeError:
                        break
                    if metric["step"] <= start:
                        lines.append(line+"\n")
                tmp=output/"metrics.resume.tmp"
                tmp.write_text("".join(lines))
                tmp.replace(log_path)
        else:
            output.mkdir(parents=True,exist_ok=False)
            (output/"run.json").write_text(json.dumps(run,indent=2)+"\n")

        @jax.jit
        def update(params, opt, grads):
            delta,opt=tx.update(grads,opt,params)
            return optax.apply_updates(params,delta),opt

        with (output/"metrics.jsonl").open("a") as log:
            for step in range(start,args.steps):
                batch,indices=read(step)
                (loss,aux),grads=grad(base,trainable,embed(batch,jax.random.fold_in(key,step)))
                grad_norm=float(optax.global_norm(grads))
                if not np.isfinite(float(loss)) or not np.isfinite(grad_norm):
                    raise FloatingPointError(f"Nonfinite loss or gradient at step {step}")
                trainable,state=update(trainable,state,grads)
                record=dict(step=step+1,loss=float(loss),gradient_norm=grad_norm,samples=indices,
                            **{k:float(v) for k,v in aux.items()})
                log.write(json.dumps(record)+"\n")
                log.flush()
                if (step+1)%args.save_every==0 or step+1==args.steps:
                    checkpointer.save(output/f"step_{step+1:08d}",{"trainable":trainable,"optimizer":state})
                    checkpointer.wait_until_finished()


if __name__=="__main__":
    main()
