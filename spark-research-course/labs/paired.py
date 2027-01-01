"""A matched, single-factor comparison for weeks 42 and 69-72."""
import argparse
import copy
import json
import platform
from pathlib import Path
import statistics
import torch
import mini_lm as task


def run(args):
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable. Check the container or select --device cpu.')
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    train, validation, test = task.make_splits()
    held = test if args.final else validation
    config = dict(device=args.device, torch=str(torch.__version__), python=platform.python_version(),
                  gpu=torch.cuda.get_device_name() if args.device=='cuda' else None,
                  factor=args.factor, seeds=args.seeds, steps=args.steps,
                  batch=args.batch, split_seed=task.SPLIT_SEED,
                  split='test' if args.final else 'validation',
                  metric='greedy exact sequence accuracy', held_examples=len(held),
                  pilot=args.smoke, learning_rate=task.LR, width=task.WIDTH,
                  symbols=task.K, length=task.LENGTH)
    train, held = train.to(args.device), held.to(args.device)
    rows, differences = [], []
    print(config['split'], '| accuracy of complete messages | baseline minus variant')
    for seed in args.seeds:
        torch.manual_seed(seed)
        baseline = task.MiniLM().to(args.device)
        variant = copy.deepcopy(baseline)
        if args.factor == 'position':
            variant.use_position = False
        else:
            variant.use_scale = False
        assert all(torch.equal(p, q) for p,q in zip(baseline.parameters(),variant.parameters()))
        generator = torch.Generator().manual_seed(seed)
        batches = torch.randint(len(train), (args.steps,args.batch), generator=generator).to(args.device)
        pair = []
        for name, model in [('baseline',baseline),('without_'+args.factor,variant)]:
            task.check_causality(model, train)
            history = task.train_one(model, train, batches, hide=False)
            task.check_causality(model, train)
            result = task.evaluate(model, held, hide=False)
            rows.append(dict(seed=seed, condition=name, history=history, **result))
            pair.append(result['greedy_exact'])
        differences.append(pair[0]-pair[1])
        print(f'{seed:4}   {pair[0]:7.2%}   {pair[1]:7.2%}  {100*differences[-1]:+7.2f} pp')
    report = dict(config=config, runs=rows, paired_differences=differences,
                  mean_difference=statistics.mean(differences),
                  sample_sd=statistics.stdev(differences) if len(differences)>1 else None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x',encoding='utf8') as f:
        f.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('Saved',args.out)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=['cpu','cuda'],required=True)
    p.add_argument('--factor', choices=['position','scale'],required=True)
    p.add_argument('--steps',type=int,default=100)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--seeds',nargs='+',type=int,default=[11,23,37])
    p.add_argument('--out',type=Path,required=True)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--final',action='store_true',help='Use reserved test split only after locking the plan')
    mode.add_argument('--smoke',action='store_true',help='Pilot with one seed and four updates')
    a=p.parse_args()
    if a.out.exists():
        p.error('Choose a new output name to preserve earlier results.')
    if min(a.steps,a.batch)<1 or len(set(a.seeds))!=len(a.seeds):
        p.error('Use positive steps and batch size. Supply distinct seeds.')
    if a.smoke:
        a.seeds,a.steps=a.seeds[:1],4
    run(a)
