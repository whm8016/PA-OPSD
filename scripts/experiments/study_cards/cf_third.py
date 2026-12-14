"""Control for a constant third-token weight, sharing the exact cf_choice loop."""
import argparse
from pathlib import Path
import torch
import cf_choice
from cf_first import first_credit as observe

@torch.no_grad()
def third_credit(pos,neg,alpha):
    assert alpha==.6
    p,_,info=observe(pos,neg,alpha)
    n=len(pos)
    w=p.new_full((n,), (1-alpha)/n)
    w[min(2,n-1)]+=alpha
    info['w']=w
    return p,w,info

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    # 'first' requests the identical sampling/positive-teacher route and alpha=.6.
    args.method='first'
    args.rule='fixed_position_three'
    args.control_sha=cf_choice.data.digest(Path(__file__))
    original=cf_choice.first_credit
    try:
        cf_choice.first_credit=third_credit
        cf_choice.run(args)
    finally:
        cf_choice.first_credit=original

if __name__=='__main__':main()
