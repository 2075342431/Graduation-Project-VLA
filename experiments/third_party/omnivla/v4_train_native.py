"""V4 omnivla training on frozen A samples; validation remains separate."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image

# Fail before importing model code if resource checks have not been completed.
if os.environ.get('V4_TRAIN_PREFLIGHT_OK') != '1':
    raise SystemExit('需要先检查 GPU、磁盘、输入 SHA256 与排他锁。')

from v4_train import _setup_model, _sample_dict


def sha256(path):
    import hashlib
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def load_split(directory, manifest):
    import csv
    # Frozen manifest is authoritative for membership. Do not train on quarantine/excluded rounds.
    with manifest.open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    root = directory
    files = [root / row['file'] for row in rows]
    assert len(files) == len(set(files)), 'duplicate sample'
    assert all(p.is_file() for p in files), 'manifest refers to missing sample'
    assert all(r['loaded'] == 'True' and r['split'] == root.name for r in rows)
    return rows


def leakage(a, b):
    for key in ['id', 'path']:
        assert not ({str(r[key]) for r in a} & {str(r[key]) for r in b}), key


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--train-manifest', default='train.csv')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=4000)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--eval-every', type=int, default=500)
    parser.add_argument('--configured', action='store_true', help='load the staged budget; CLI budget only applies to the initial creation')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.configured:
        saved=json.loads((args.output/'config.json').read_text())
        for k in ['steps','batch_size','lr','rank','seed','eval_every','train_manifest']:
            setattr(args,k,saved[k])
    assert args.train_manifest in ['train.csv','balanced.csv']
    train_manifest = args.data / args.train_manifest
    val_manifest = args.data / 'val.csv'
    train = load_split(args.data / 'samples/train', train_manifest)
    val = load_split(args.data / 'samples/val', val_manifest)
    leakage(train, val)
    assert len(train) == (3644 if args.train_manifest == 'train.csv' else 2031)
    assert args.steps % args.eval_every == 0 and args.steps > 0
    args.output.mkdir(exist_ok=True, parents=True)
    if args.dry_run:
        assert not (args.output/'dry_run.json').exists(), 'do not overwrite a prior test'
    if not (args.output / 'config.json').exists():
        config = dict(schema='v4.omnivla.train.native.v1', train_manifest=args.train_manifest, val_manifest=val_manifest.name,
                      train_windows=len(train), val_windows=len(val), steps=args.steps, batch_size=args.batch_size,
                      lr=args.lr, rank=args.rank, seed=args.seed, eval_every=args.eval_every,
                      prompt='xxxx', optimizer='AdamW', grad_clip_norm=1.0, train_dtype='bfloat16',
                      trainable='last-four-layer Q/V low-rank plus action-head MLP low-rank',
                      weights_initial='frozen omnivla-original plus zero-initialized adapter',
                      train_source_sha256=sha256(train_manifest), val_source_sha256=sha256(val_manifest))
        (args.output / 'config.json').write_text(json.dumps(config, indent=2))
    else:
        config=json.loads((args.output/'config.json').read_text())
        if 'schema' not in config and config.get('prompt')=='xxxx':
            assert config['train_manifest'] in ['train.csv','balanced.csv']
            assert config['steps']==4000 and config['batch_size']==2 and config['lr']==0.0002 and config['rank']==8 and config['seed']==0 and config['eval_every']==500
            config.update(schema='v4.omnivla.train.native.v1',val_manifest='val.csv',train_windows=len(train),val_windows=len(val),
                          optimizer='AdamW',grad_clip_norm=1.0,train_dtype='bfloat16',
                          trainable='last-four-layer Q/V low-rank plus action-head MLP low-rank',
                          weights_initial='frozen omnivla-original plus zero-initialized adapter',
                          train_source_sha256=sha256(train_manifest),val_source_sha256=sha256(val_manifest))
            (args.output/'config.json').write_text(json.dumps(config,indent=2))
        assert config['train_manifest']==args.train_manifest
        assert config.get('val_manifest', val_manifest.name) in ('val.csv', str(val_manifest))
        assert config.get('train_source_sha256','')==sha256(train_manifest), 'manifest hash mismatch'
        assert config.get('val_source_sha256','')==sha256(val_manifest), 'val manifest hash mismatch' 
        for k in ['steps','batch_size','lr','rank','seed','eval_every']:
            if not args.dry_run:
                assert config[k] == getattr(args,k), k
        if not args.dry_run:
            assert config['train_windows']==len(train) and config['val_windows']==len(val)

    torch = __import__('v4_train').r.torch
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg, mods, trainable, model, vla, head, projector, device, patches, tokenizer, processor = _setup_model(args.rank)
    assert patches == 513 and str(device).startswith('cuda')
    all_params = list(vla.parameters()) + list(head.parameters()) + list(projector.parameters())
    trainable_ids = {id(p) for p in trainable}
    assert all(p.requires_grad == (id(p) in trainable_ids) for p in all_params)
    assert config['prompt']=='xxxx'
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)

    def batch_for(row):
        item = _sample_dict(args.data/'samples/train'/row['file'])
        assert item['instruction']
        batch = model.data_transformer_omnivla(item['current'], 'xxxx', item['target'], item['goal_pose'], __import__('v4_train').r.PurePromptBuilder, tokenizer, processor)
        masks = __import__('v4_train').r.get_current_action_mask(batch['labels'][:,1:]) | __import__('v4_train').r.get_next_actions_mask(batch['labels'][:,1:])
        assert int(masks.sum()) == 32
        batch['actions'] = torch.from_numpy(item['actions'].copy()).unsqueeze(0).to(device).to(torch.bfloat16)
        return batch, item

    if args.dry_run:
        assert args.steps >= 2
        vla.eval(); head.eval(); projector.eval()
        valrow=val[0]; vi=_sample_dict(args.data/'samples/val'/valrow['file'])
        vb=model.data_transformer_omnivla(vi['current'],'xxxx',vi['target'],vi['goal_pose'],__import__('v4_train').r.PurePromptBuilder,tokenizer,processor)
        with torch.inference_mode():
            torch.manual_seed(0)
            vbefore,_=__import__('v4_train').r.run_forward_pass(model,vla,head,None,projector,vb,tokenizer,device,True,False,False,patches,False,mode='vali')
        vla.train(); head.train()
        row=train[0]
        before={k:v.detach().float().clone() for k,v in mods.state_dict().items()}
        batch,item=batch_for(row)
        target=torch.from_numpy(item['actions'].copy()).unsqueeze(0).to(device).float()
        losses=[];gnorms=[]
        for trial in range(2):
            optimizer.zero_grad(set_to_none=True)
            predicted,mode=__import__('v4_train').r.run_forward_pass(model,vla,head,None,projector,batch,tokenizer,device,True,False,False,patches,False,mode='train')
            loss=(predicted.float()-target).abs().mean()
            loss.backward()
            grads=[p.grad.detach().float().norm().item() for p in trainable]
            assert all(math.isfinite(x) for x in grads) and any(x>0 for x in grads)
            gradnorm=torch.nn.utils.clip_grad_norm_(trainable,1.0)
            assert torch.isfinite(gradnorm)
            optimizer.step()
            losses.append(float(loss.detach()));gnorms.append(float(gradnorm))
        deltas={k:float((v.detach().float()-before[k]).abs().max()) for k,v in mods.state_dict().items()}
        assert min(deltas.values())>0 and all(math.isfinite(v) for v in deltas.values())
        with torch.inference_mode():
            torch.manual_seed(0)
            vbout,_=__import__('v4_train').r.run_forward_pass(model,vla,head,None,projector,vb,tokenizer,device,True,False,False,patches,False,mode='vali')
        torch.cuda.synchronize()
        report=dict(train_file=row['file'],val_file=valrow['file'],losses=losses,grad_norms=gnorms,num_grads=len(grads),grad_min=min(grads),grad_max=max(grads),
                    max_delta_by_param=deltas,peak_memory_mib=torch.cuda.max_memory_allocated()/2**20,mode_train=int(mode),mode_val=6,
                    prompt=processor.tokenizer.decode(batch['input_ids'][0]),action_mask=32,trainable_params=sum(p.numel() for p in trainable),
                    val_outputs_finite=bool(torch.isfinite(vbout).all()),val_changed=bool((vbefore.float()-vbout.float()).abs().max()>0))
        assert report['val_outputs_finite']
        (args.output/'dry_run.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2)[:3500],flush=True)
        return
    start_step = 0
    if args.resume:
        saved = torch.load(args.resume, map_location='cpu', weights_only=False)
        assert saved['rank']==args.rank and saved['config']==config
        mods.load_state_dict(saved['mods'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        start_step = saved['step']
        random.setstate(saved['python_rng'])
        np.random.set_state(saved['numpy_rng'])
        torch.set_rng_state(saved['torch_rng'])
        print('RESUME', start_step, flush=True)
    order = sorted(range(len(train)), key=lambda i: sha256(args.data/'samples/train'/train[i]['file']))
    rng = random.Random(args.seed)
    rng.shuffle(order)
    val_order = sorted(range(len(val)), key=lambda i: sha256(args.data/'samples/val'/val[i]['file']))
    partial = args.output / 'progress.jsonl'
    completed = start_step
    log = args.output / 'steps.jsonl'

    vla.eval(); head.eval(); projector.eval(); mods.train()
    history=[json.loads(l) for l in partial.read_text().splitlines()] if partial.is_file() else []
    history=[h for h in history if h['step']<=completed]
    best=min((h['val_l1_loss'] for h in history),default=math.inf)
    started=time.time()
    while completed < args.steps:
        optimizer.zero_grad(set_to_none=True)
        losses=[]
        for j in range(args.batch_size):
            step_index = completed * args.batch_size + j
            row = train[order[step_index % len(order)]]
            batch, item = batch_for(row)
            predicted, mode = __import__('v4_train').r.run_forward_pass(model, vla, head, None, projector, batch, tokenizer, device, True, False, False, patches, False, mode='train')
            assert int(mode.item()) == 6 and predicted.shape == (1, 8, 4)
            target=torch.from_numpy(item['actions'].copy()).unsqueeze(0).to(device).float()
            losses.append((predicted[0].float() - target[0]).abs().mean())
        loss = torch.stack(losses).mean()
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable)
        norm = torch.nn.utils.clip_grad_norm_(trainable,1.0)
        optimizer.step()
        completed += 1
        with log.open('a') as f: f.write(json.dumps(dict(step=completed,train_loss=float(loss.detach()),grad_norm=float(norm),seconds=time.time()-started))+chr(10))
        if completed % 25 == 0 or completed == args.steps:
            print('STEP',completed,'LOSS',float(loss.detach()),'SEC',round(time.time()-started,1),flush=True)
        if completed % args.eval_every == 0 or completed == args.steps:
            vla.eval(); head.eval(); mods.eval()
            el=[]
            with torch.inference_mode():
                for index in val_order:
                    row=val[index]
                    item=_sample_dict(args.data/'samples/val'/row['file'])
                    batch=model.data_transformer_omnivla(item['current'],'xxxx',item['target'],item['goal_pose'],__import__('v4_train').r.PurePromptBuilder,tokenizer,processor)
                    assert int((__import__('v4_train').r.get_current_action_mask(batch['labels'][:,1:])|__import__('v4_train').r.get_next_actions_mask(batch['labels'][:,1:])).sum())==32
                    predicted,mode=__import__('v4_train').r.run_forward_pass(model,vla,head,None,projector,batch,tokenizer,device,True,False,False,patches,False,mode='vali')
                    assert int(mode.item())==6 and predicted.shape==(1,8,4)
                    target=torch.from_numpy(item['actions'].copy()).unsqueeze(0).to(device).float()
                    el.append(float((predicted.float()-target).abs().mean()))
            vla.train();head.train();mods.train()
            val_loss=float(np.mean(el))
            state=dict(step=completed,rank=args.rank,mods=mods.state_dict(),optimizer=optimizer.state_dict(),config=config,
                       python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state())
            torch.save(state,args.output/'last.pt')
            torch.save(state,args.output/f'checkpoint-{completed:04d}.pt')
            if val_loss < best:
                best=val_loss
                torch.save(state,args.output/'best.pt')
            with partial.open('a') as f: f.write(json.dumps(dict(step=completed,train_loss=float(loss.detach()),val_l1_loss=val_loss,val_samples=len(el),train_windows=len(train),val_windows=len(el)))+chr(10))
            print('EVAL',completed,'VAL_L1',val_loss,flush=True)
            summary=dict(config=config,status='running',last_step=completed,last_val_l1=val_loss,best_val_l1=best,checkpoint=str(args.output/'last.pt'),best_checkpoint=str(args.output/'best.pt'))
            (args.output/'status.json').write_text(json.dumps(summary,indent=2))
    final_val = next((h['val_l1_loss'] for h in history if h['step']==completed),None)
    if final_val is None:
        final_val = val_loss
    (args.output/'status.json').write_text(json.dumps(dict(config=config,status='complete',last_step=completed,best_val_l1=best,last_val_l1=final_val,checkpoint=str(args.output/'last.pt'),best_checkpoint=str(args.output/'best.pt')),indent=2))
    print('V4_TRAIN_COMPLETE',completed,args.output,flush=True)

if __name__=='__main__': main()
