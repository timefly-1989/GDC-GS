"""Optional reconstruction driver for the registered experiments, given the original upstream environment.
Put this file with the other experiment scripts in <root>/results/<fresh experiment name>.
Run the preparation stages in README.md first. Scoring is slow and uses one visible GPU.
"""
from prepare import *
from follow import schedule
import retry,queue_more
plan=load(W/'plan.json')
a=[(c,m,0) for c in plan['dev_empty'] for m in plan['empty_arms']]+[(row['case'],m,0) for row in plan['panel'] for m in plan['arms']]
b=schedule()
b[9:9]=[(row['case'],m,0) for m in plan['arms'] for row in load(W/'middle_plan.json')['panel']]
assert len(a)==27 and len(b)==61
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--rank',type=int,default=0)
    parser.add_argument('--shards',type=int,default=1)
    args=parser.parse_args()
    assert 0<=args.rank<args.shards
    for i,j in enumerate(a+b):
        if i%args.shards!=args.rank:continue
        (retry.run if i<len(a) else queue_more.run)(*j)