"""统一的 Drain pkl 重建脚本。"""
import os
import re
import sys
import pickle
import argparse

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)

from Drain.Drain import LogParser as DrainParser
from evaluation.settings import benchmark_settings
from evaluation.utils.post_process import correct_single_template

# 替换 Drain 的读文件方式，避免中文 Windows 下的编码错误
def patch_drain_encoding():
    """用常量内存探测文件编码并加载日志。"""
    def log_to_dataframe(self, log_file, regex, headers, logformat):
        encoding = None
        for enc in ('utf-8', 'gbk', 'latin-1'):
            try:
                with open(log_file, 'rb') as raw_file:
                    for raw_line in raw_file:
                        raw_line.decode(enc)
                encoding = enc
                break
            except UnicodeDecodeError:
                continue
        if encoding is None:
            encoding = 'utf-8'
        log_messages = []
        linecount = 0
        with open(log_file, 'r', encoding=encoding, errors='replace') as text_file:
            for line in text_file:
                try:
                    match = regex.search(line.strip())
                    message = [match.group(header) for header in headers]
                    log_messages.append(message)
                    linecount += 1
                except Exception:
                    print('[Warning] Skip line: ' + line)
        logdf = pd.DataFrame(log_messages, columns=headers)
        logdf.insert(0, 'LineId', None)
        logdf['LineId'] = [i + 1 for i in range(linecount)]
        print('Total lines: ', len(logdf))
        return logdf

    DrainParser.log_to_dataframe = log_to_dataframe

NUM_UNIT_REGEX = r'\d+(\.\d+)?\s*[KGTM]B'
HTTP_VER_REGEX = r'HTTP/\d+\.\d+'
NUM_REGEX = r'(?<=[^A-Za-z0-9])(\-?\+?\d+)(?=[^A-Za-z0-9])'
NUM_ENDSWITH_REGEX = r'(?<=[^A-Za-z])\d+$'

HEX_REGEX = r'0x[0-9a-fA-F]+'
HEX_REGEX_EAT_PUNCT = r'0x[0-9a-fA-F]+[,;:]?'
DATASETS_HEX_EAT_PUNCT = set()

RETOK_ENHANCED_REGEX = [
    r'\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b',
    r'\b(?:[a-z_][a-zA-Z0-9_]*\.){2,}[A-Za-z_][a-zA-Z0-9_]*\b',
    r'\b(?:java|javax|org|com)\.[a-zA-Z0-9_.]*(?:Exception|Error|Throwable)\b',
    r'(?:/[a-zA-Z0-9_.\-]+){2,}/?',
    r'\bhdfs://[^\s,;\]]+',
    r'\bblk_-?\d+(?:_\d+)?\b',
    r'\bcontainer_\d+_\d+_\d+_\d+\b',
    r'\bapplication_\d+_\d+\b',
    r'\battempt_\d+_\d+_[mr]_\d+_\d+\b',
    r'\brdd_\d+_\d+\b',
    r'\bbroadcast_\d+_piece\d+\b',
]

COMMON_REGEX = [
    r'::ffff:(\d+\.){3}\d+',
    r'[\w.\-]+\.c:\d+',
    HEX_REGEX,
]

CUSTOM_REGEX = {}   # 已清空：不再使用任何数据集特定的自定义正则

DATASETS_DROP_REGEX = {}

REGEX_REPAIR = {}

_P1_RE = re.compile(r'^(?P<lit>(?:[^\\\d()\[\]|+*?{}]|\\.)+)(?P<num>\\d(?:\{[^}]*\})?\+?)$')
_P2_RE = re.compile(r'\\s(?:\+|\*)?$')
_NO_P1P2 = os.environ.get('REGEN_NO_P1P2', '0') == '1'

# 把官方预处理正则按两条通用规则改写
def sanitize_official_pattern(p):
    """对官方 settings.py 的单条预处理正则套用 P1/P2。返回改写后的模式。"""
    if _NO_P1P2:
        return p
    m = _P1_RE.match(p)
    if m:
        p = r'(?<=%s)%s' % (m.group('lit'), m.group('num'))
    if _P2_RE.search(p):
        p = _P2_RE.sub(r'(?=\\s)', p)
    return p

# 生成分簇阶段使用的正则列表
def build_rex(dataset_name):
    setting = benchmark_settings[dataset_name]
    drop = DATASETS_DROP_REGEX.get(dataset_name, set())
    repair = REGEX_REPAIR.get(dataset_name, {})
    eat = dataset_name in DATASETS_HEX_EAT_PUNCT
    rex = [NUM_UNIT_REGEX]
    for r0 in COMMON_REGEX:
        r = HEX_REGEX_EAT_PUNCT if (r0 == HEX_REGEX and eat) else r0
        if r not in rex and r not in drop and r0 not in drop:
            rex.append(r)
    for r in CUSTOM_REGEX.get(dataset_name, []):
        if r not in rex and r not in drop:
            rex.append(r)
    for r0 in setting.get('regex', []):
        r = repair.get(r0, r0)
        r = sanitize_official_pattern(r)
        if r not in rex and r not in drop and r0 not in drop:
            rex.append(r)
    for r in (NUM_REGEX, NUM_ENDSWITH_REGEX):
        if r not in rex:
            rex.append(r)
    return rex

# 生成重算模板串阶段使用的正则列表
def build_retok_rex(dataset_name):
    """retok 专用掩码正则（**不动 Drain 分簇**）。"""
    setting = benchmark_settings[dataset_name]
    drop = DATASETS_DROP_REGEX.get(dataset_name, set())
    repair = REGEX_REPAIR.get(dataset_name, {})
    eat = dataset_name in DATASETS_HEX_EAT_PUNCT
    rex = [NUM_UNIT_REGEX]
    for r0 in COMMON_REGEX:
        r = HEX_REGEX_EAT_PUNCT if (r0 == HEX_REGEX and eat) else r0
        if r not in rex and r not in drop and r0 not in drop:
            rex.append(r)
    for r in RETOK_ENHANCED_REGEX:
        if r not in rex:
            rex.append(r)
    custom_list = [r'/(\d+\.){3}\d+(:\d+)?'] + list(CUSTOM_REGEX.get(dataset_name, []))
    for r in custom_list:
        if r not in rex and r not in drop:
            rex.append(r)
    for r0 in setting.get('regex', []):
        r = repair.get(r0, r0)
        r = sanitize_official_pattern(r)
        if r not in rex and r not in drop and r0 not in drop:
            rex.append(r)
    for r in (NUM_REGEX, NUM_ENDSWITH_REGEX):
        if r not in rex:
            rex.append(r)
    return rex

# 按词的位置做归一化，把变量替换成 <*>
def pp_structural(template, max_iter=8):
    """v2 脚本那套：路径(PS) / 布尔与常见用户名(BL,US) / 纯数字(DG) / 变量合并(DV,CV)。"""
    boolean = {'true', 'false'}
    default_strings = {'null', 'root', 'admin'}
    path_delimiters = {r'\s', r'\,', r'\!', r'\;', r'\:',
                       r'\=', r'\|', r'\"', r'\'',
                       r'\[', r'\]', r'\(', r'\)', r'\{', r'\}'}
    token_delimiters = path_delimiters.union(
        {r'\.', r'\-', r'\+', r'\@', r'\#', r'\$', r'\%', r'\&'})

    def once(t):
        t = t.strip()
        t = re.sub(r'\s+', ' ', t)

        p_tokens = re.split('(' + '|'.join(path_delimiters) + ')', t)
        new_p = []
        for p in p_tokens:
            if re.match(r'^(\/[^\/]+)+$', p):
                p = '<*>'
            new_p.append(p)
        t = ''.join(new_p)

        tokens = re.split('(' + '|'.join(token_delimiters) + ')', t)
        new_t = []
        for token in tokens:
            for to_replace in boolean.union(default_strings):
                if token.lower() == to_replace.lower():
                    token = '<*>'
            if re.match(r'^\d+$', token):
                token = '<*>'
            if re.match(r'^[^\s\/]*<\*>[^\s\/]*$', token):
                if token != '<*>/<*>':
                    token = '<*>'
            new_t.append(token)
        t = ''.join(new_t)

        for pattern in (r'<\*>\.<\*>', r'<\*><\*>'):
            while True:
                prev = t
                t = re.sub(pattern, '<*>', t)
                if prev == t:
                    break
        return t

    cur = template
    for _ in range(max_iter):
        nxt = once(cur)
        if nxt == cur:
            return nxt
        cur = nxt
    return cur

# 只做官方归一化，反复执行直到结果不再变化
def pp_official(template, max_iter=8):
    """只做官方 correct_single_template、并迭代到不动点。"""
    cur = str(template)
    for _ in range(max_iter):
        nxt = correct_single_template(cur)
        if nxt == cur:
            return nxt
        cur = nxt
    return cur

# 计算分数时统一使用的归一化入口
def pp_fixed(template, max_iter=8):
    """模板后处理的**唯一入口**：先结构性归一化（PS/BL/US/DG/WV/DV/CV），
    再套官方那串分隔符合并，两边都推到不动点。理由见本节开头。"""
    cur = pp_structural(template)
    for _ in range(max_iter):
        nxt = correct_single_template(cur)
        if nxt == cur:
            return nxt
        cur = nxt
    return cur

ST_OVERRIDE = {}

DATASETS = ['Proxifier', 'Apache', 'OpenSSH', 'OpenStack', 'Zookeeper',
            'HealthApp', 'Hadoop', 'Spark', 'Linux', 'Mac']

INPUT_DIR = os.path.join(BASE, 'full_dataset')
NEW_DIR = os.path.join(BASE, 'temp', 'drain_new')

# 统计原始日志有多少行
def count_lines(path):
    """数一下原始日志有多少行。Drain 会跳掉匹配不上格式的行，"""
    n = 0
    last = b''
    with open(path, 'rb') as f:
        while True:
            b = f.read(4 << 20)
            if not b:
                break
            n += b.count(b'\n')
            last = b[-1:]
    if last and last != b'\n':
        n += 1
    return n

# 统计真值中不同模板的个数
def gt_template_count(dataset_name):
    """真值里有多少个不同的模板，用来判断有没有裂解。"""
    p = os.path.join(INPUT_DIR, dataset_name,
                     f'{dataset_name}_full.log_structured.csv')
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p, dtype=str)
    if 'EventTemplate' not in df.columns:
        return None
    return len(set(df['EventTemplate'].astype(str)))

# 处理一个数据集：跑 Drain 分簇并保存成 pkl
def run_one(dataset_name, suffix='_full'):
    setting = benchmark_settings[dataset_name]
    log_file = setting['log_file'].replace('_2k', suffix)
    log_dir = os.path.join(INPUT_DIR, os.path.dirname(log_file))
    log_name = os.path.basename(log_file)
    log_path = os.path.join(log_dir, log_name)

    if not os.path.exists(log_path):
        print(f'  {dataset_name}: 找不到日志 {log_path}')
        return None

    st = ST_OVERRIDE.get(dataset_name, setting['st'])
    depth = setting['depth']
    rex = build_rex(dataset_name)
    print(f'  {dataset_name}: st={st}'
          f'{"(已修正)" if dataset_name in ST_OVERRIDE else ""}'
          f' depth={depth} 正则{len(rex)}条')

    parser = DrainParser(
        log_format=setting['log_format'],
        indir=log_dir,
        outdir=NEW_DIR,
        depth=depth,
        st=st,
        rex=rex,
    )
    parser.parse(log_name)

    csv_path = os.path.join(NEW_DIR, log_name + '_structured.csv')
    if not os.path.exists(csv_path):
        print(f'  {dataset_name}: 没产出 {csv_path}')
        return None

    df = pd.read_csv(csv_path, dtype=str)
    result = {}
    seen = {}
    for idx, row in df.iterrows():
        raw = str(row['EventTemplate'])
        tpl = seen.get(raw)
        if tpl is None:
            tpl = pp_fixed(raw)
            seen[raw] = tpl
        result[idx] = tpl

    n_raw = count_lines(log_path)
    n_parsed = len(df)
    n_tpl = len(set(result.values()))
    n_gt = gt_template_count(dataset_name)
    flag = ''
    if n_raw != n_parsed:
        flag = f'  <<< 行数对不上！原始 {n_raw} / 解析 {n_parsed}，键会错位'
    ratio = f'{n_tpl / n_gt:.2f}x' if n_gt else '?'
    print(f'  {dataset_name}: {n_parsed} 行, {n_tpl} 个模板'
          f'（真值 {n_gt}, 比值 {ratio}）{flag}')
    return result

# 命令行入口：批量生成各数据集的 pkl
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('datasets', nargs='*', help='数据集名，留空=全部 10 个')
    ap.add_argument('--apply', action='store_true',
                    help='写回根目录的 drain_<ds>_full.pkl（默认只写 temp/drain_new/）')
    args = ap.parse_args()

    datasets = args.datasets or DATASETS
    out_dir = BASE if args.apply else NEW_DIR
    os.makedirs(NEW_DIR, exist_ok=True)

    print(f'输出目录：{out_dir}')
    patch_drain_encoding()

    for ds in datasets:
        print(f'\n=== {ds} ===')
        sys.stdout.flush()
        result = run_one(ds)
        if result is None:
            continue
        pkl_path = os.path.join(out_dir, f'drain_{ds}_full.pkl')
        with open(pkl_path, 'wb') as f:
            pickle.dump(result, f)
        print(f'  -> {pkl_path}')
        sys.stdout.flush()
    print('\n=== 完成 ===')

if __name__ == '__main__':
    main()
