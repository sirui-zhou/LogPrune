import argparse
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from logprune import evaluate

ALL = ['Apache', 'BGL', 'Hadoop', 'HDFS', 'HealthApp', 'HPC', 'Linux', 'Mac',
       'OpenSSH', 'OpenStack', 'Proxifier', 'Spark', 'Thunderbird', 'Zookeeper']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred_dir', default=os.path.join(ROOT, '_pred'))
    ap.add_argument('--gt', default=os.environ.get('LOGPRUNE_GT',
                                                   os.path.join(ROOT, 'dataset')))
    ap.add_argument('--datasets', default='all')
    ap.add_argument('--ruler', default='official', choices=['official', 'raw', 'pp'])
    args = ap.parse_args()

    os.environ['LOGPRUNE_GT'] = args.gt
    names = ALL if args.datasets == 'all' else [x.strip() for x in args.datasets.split(',')]

    print('%-12s %6s %6s %6s %6s' % ('Dataset', 'GA', 'PA', 'FGA', 'FTA'))
    rows = []
    for ds in names:
        path = os.path.join(args.pred_dir, ds + '.json')
        if not os.path.exists(path):
            print('%-12s %s' % (ds, 'missing prediction'))
            continue
        pred = json.load(open(path, encoding='utf-8'))['templates']
        m = evaluate.score4(ds, [str(x) for x in pred], ruler=args.ruler)
        rows.append(m)
        print('%-12s %6.1f %6.1f %6.1f %6.1f'
              % (ds, m['GA'] * 100, m['PA'] * 100, m['FGA'] * 100, m['FTA'] * 100))
    if rows:
        print('-' * 42)
        print('%-12s %6.1f %6.1f %6.1f %6.1f'
              % ('Average',
                 statistics.mean(r['GA'] for r in rows) * 100,
                 statistics.mean(r['PA'] for r in rows) * 100,
                 statistics.mean(r['FGA'] for r in rows) * 100,
                 statistics.mean(r['FTA'] for r in rows) * 100))


if __name__ == '__main__':
    main()
