import sys

from . import cache, parser, verifier
from .cache import policy, store, tree
from .parser import (cluster, gate, group, learner, light, llm, revise,
                     semantic, triage)
from .verifier import (audit, check, normalize, normops, operators, parens,
                       replay, rules, standardize)

for _name, _mod in {
    'cache': store,
    'cache_tree': tree,
    'policy': policy,
    'cluster': cluster,
    'gate': gate,
    'grouping': group,
    'light_parser': light,
    'llm': llm,
    'repair': revise,
    'small_gate': learner,
    'semantic_gate': semantic,
    'triage': triage,
    'normalize': normalize,
    'postprocess': standardize,
    'pp_ops': operators,
    'rules_c0c5': rules,
    'verifier': check,
    'paren_merge': parens,
    'replay2': replay,
    'audit': audit,
}.items():
    sys.modules['logprune.' + _name] = _mod

from .verifier.normalize import (NormalizeConfig, WILDCARD, normalize_template,
                                 normalize_templates)
from .verifier.check import verify, VerifyResult

__all__ = ['NormalizeConfig', 'WILDCARD', 'normalize_template',
           'normalize_templates', 'verify', 'VerifyResult']
