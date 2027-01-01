"""Week 62. Two real CPU processes exchange scalar gradients through local pipes.

Each worker receives its own examples. The parent sums partial gradients and
counts, then sends the result back. No network or PyTorch is required.
"""
import argparse
import math
import multiprocessing
import os

DATA = [(-1,0), (1,0), (1,0), (2,3)]


def worker(pipe, rows, weight):
    try:
        total = sum(2 * (weight*x - y)*x for x,y in rows)
        pipe.send((os.getpid(),total,len(rows)))
        if not pipe.poll(30):
            raise TimeoutError('No aggregate arrived.')
        numerator, count = pipe.recv()
        pipe.send(weight - 0.1*numerator/count)
    finally:
        pipe.close()


def receive(endpoint):
    if not endpoint.poll(30):
        raise TimeoutError('No response from the local worker.')
    return endpoint.recv()


def run(split):
    ctx = multiprocessing.get_context('spawn')
    tasks=[]
    try:
        for part in (DATA[:split],DATA[split:]):
            host,child=ctx.Pipe()
            process=ctx.Process(target=worker,args=(child,part,1.0))
            process.start()
            child.close()
            tasks.append((host,process))
        messages=[receive(host) for host,_ in tasks]
        assert len(set(row[0] for row in messages))==2
        sums=sum(row[1] for row in messages)
        count=sum(row[2] for row in messages)
        assert count==len(DATA)
        for host,_ in tasks:
            host.send((sums,count))
        weights=[receive(host) for host,_ in tasks]
        for rank,(pid,total,num) in enumerate(messages):
            print(f'Worker {rank}  rows={num}  mean gradient={total/num:+.4f}  weight={weights[rank]:.4f}')
        # Compute a centered finite difference as an independent full-batch check.
        def objective(w):
            return sum((w*x-y)**2 for x,y in DATA)/len(DATA)
        h=1e-5
        reference=(objective(1+h)-objective(1-h))/(2*h)
        assert math.isclose(sums/count,reference,abs_tol=1e-9)
        assert all(math.isclose(w,1-0.1*reference,abs_tol=1e-9) for w in weights)
        for _,process in tasks:
            process.join(10)
            if process.exitcode!=0:
                raise RuntimeError('A worker did not exit cleanly.')
        print('PASS. Both workers agree with the full-batch numerical derivative.')
    finally:
        for host,process in tasks:
            host.close()
            if process.is_alive():
                process.terminate()
                process.join()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split',type=int,choices=(1,2,3),default=3)
    run(parser.parse_args().split)
