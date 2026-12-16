"""Syntax-based proxies for diagnostics over standalone C/C++ functions."""
from collections import Counter
from hashlib import blake2b
import re

from src.equivalence import equivalent_views
from src.variable_context import PARSER, bindings


CONTROL = {'if_statement','for_statement','while_statement','do_statement','switch_statement',
           'conditional_expression','for_range_loop','try_statement'}
OPS = {'assignment_expression','binary_expression','unary_expression','update_expression',
       'subscript_expression','pointer_expression','field_expression','return_statement'}
WORDS = re.compile(r'[A-Za-z_]\w*|[0-9]+|[^\s]')
OPEN = {'identifier','field_identifier','qualified_identifier'}


def function_body(code):
    root = PARSER.parse(code).root_node
    children = [n for n in root.named_children if n.type != 'comment']
    if not root.has_error and len(children)==1 and children[0].type=='function_definition':
        return children[0].child_by_field_name('body')
    return None


def describe(code, *, contexts=False):
    """Extract exact syntax proxies and a variable-name-free shape signature."""
    data = code.encode()
    body = function_body(data)
    if body is None:
        return None
    stack = [(body,'body','function')]
    behavior, shape, spans = set(), Counter(), []
    while stack:
        node, control, parent = stack.pop()
        kind = node.type
        if kind=='comment':
            continue
        shape[parent,kind] += 1
        role = control
        if kind in CONTROL:
            control = kind
        key = None
        if kind=='call_expression':
            callee = node.child_by_field_name('function')
            if callee and callee.type in ('field_expression','qualified_identifier'):
                callee = callee.child_by_field_name('field') or callee.child_by_field_name('name')
            if callee and callee.type in OPEN:
                name = callee.text.decode()
                if len(name)<=80:
                    key = ('call',name,role)
        elif kind in OPS:
            operator = node.child_by_field_name('operator')
            key = ('op',kind+(operator.text.decode() if operator else ''),role)
        if key is not None:
            if contexts and len(spans)<24 and key not in behavior:
                spans.append((key,node.start_byte,node.end_byte))
            behavior.add(key)
        stack.extend((c,control,kind) for c in reversed(node.named_children))
    signature = blake2b(repr(sorted(shape.items())).encode(),digest_size=12).digest()
    if contexts:
        # Prefix preference breaks ties. Calls get priority over generic operations.
        spans = sorted(spans,key=lambda x:(x[0][0]!='call',x[1]))[:4]
        windows = []
        for left,right in sorted((max(0,a-32),min(len(data),b+32,a+128)) for _,a,b in spans):
            if windows and left<=windows[-1][1]:
                windows[-1][1] = max(right,windows[-1][1])
            else:
                windows.append([left,right])
        pieces = [data[a:b].decode(errors='ignore') for a,b in windows]
        return behavior,shape,'\n'.join(pieces)
    return behavior,signature


def lex_grams(code):
    words = WORDS.findall(code[:4096])
    return set(zip(words,words[1:],words[2:]))


def jaccard(left, right):
    common = len(left & right)
    return common/max(1,len(left)+len(right)-common)


def shape_distance(left, right):
    return 1-sum((left & right).values())/max(1,sum((left | right).values()))


def rename_local(code):
    """Rename one conservative local binding, or return None for ambiguous code."""
    status, sites = bindings(code)
    if status!='eligible' or equivalent_views(code) is None:
        return None
    data = code.encode()
    body = function_body(data)
    used = set(re.findall(rb'[a-zA-Z_][a-zA-Z0-9_]*',data))
    patterns = {}
    for use,declarations,target in sites:
        declaration = declarations[target]
        if declaration[0]>=body.start_byte:
            patterns.setdefault(declaration,set()).add(use)
    for declaration,uses in sorted(patterns.items()):
        start,end = declaration
        name = data[start:end]
        if not re.fullmatch(rb'[a-z_][a-zA-Z0-9_]*',name):
            continue
        spans = sorted({declaration,*uses})
        matches = [m.span() for m in re.finditer(rb'(?<![a-zA-Z0-9_])'+name+rb'(?![a-zA-Z0-9_])',data)]
        if matches!=spans:
            continue
        names = [pattern*(len(name)//len(pattern)+1) for pattern in (b'zq',b'qv',b'vx',b'jx',b'xr')]
        replacement = next((x[:len(name)] for x in names if x[:len(name)] not in used),None)
        if replacement is None:
            continue
        changed = data
        for a,b in reversed(spans):
            changed = changed[:a]+replacement+changed[b:]
        original,variant = describe(code,contexts=True),describe(changed.decode(),contexts=True)
        if variant and original[:2]==variant[:2]:
            return changed.decode()
    return None
