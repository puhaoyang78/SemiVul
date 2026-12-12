"""Conservative lexical bindings for single C/C++ functions in the C++ grammar."""

import re

import tree_sitter_cpp
from tree_sitter import Language, Parser


PARSER = Parser(Language(tree_sitter_cpp.language()))
UNSUPPORTED = {'lambda_expression', 'function_definition', 'class_specifier', 'union_specifier',
               'enum_specifier', 'type_definition', 'alias_declaration', 'using_declaration',
               'structured_binding_declarator', 'for_range_loop', 'catch_clause', 'parameter_declaration',
               'template_declaration', 'gnu_asm_expression', 'attribute_declaration', 'macro_type_specifier'}
SKIP_USES = {'call_expression', 'qualified_identifier', 'template_argument_list', 'type_descriptor',
             'field_designator', 'offsetof_expression', 'namespace_identifier', 'attribute_specifier'}


class Ambiguous(ValueError):
    pass


def declared_name(node):
    while node and node.type in ('pointer_declarator', 'reference_declarator', 'array_declarator'):
        if node.type == 'reference_declarator':
            node = node.named_children[-1]
        else:
            node = node.child_by_field_name('declarator')
    if not node or node.type != 'identifier':
        raise Ambiguous
    return node


def bindings(code):
    """Return byte spans, visible declaration spans and the zero-based target index."""
    if '#' in code or re.search(r'\b[A-Z_][A-Z_0-9]*\s*\(', code):
        return 'macro', []
    root = PARSER.parse(code.encode()).root_node
    functions = [n for n in root.named_children if n.type != 'comment']
    if root.has_error or len(functions) != 1 or functions[0].type != 'function_definition':
        return 'parse', []
    function = functions[0]
    body = function.child_by_field_name('body')
    declarator = function.child_by_field_name('declarator')
    while declarator and declarator.type in ('pointer_declarator', 'reference_declarator'):
        declarator = declarator.named_children[-1]
    if not body or body.type != 'compound_statement' or not declarator or declarator.type != 'function_declarator':
        return 'signature', []
    seen, sites = set(), []

    def declare(name, scope):
        if name.text in seen or name.text.isupper():
            raise Ambiguous
        seen.add(name.text)
        scope[name.text] = name.byte_range

    def visit(node, scope, allow=True):
        kind = node.type
        if kind in UNSUPPORTED or kind.startswith('preproc_') or (kind == 'struct_specifier' and
                                                                 node.child_by_field_name('body')):
            raise Ambiguous
        if kind in ('compound_statement', 'for_statement'):
            scope = scope.copy()
        if kind == 'declaration':
            if node.parent.type not in ('compound_statement', 'for_statement'):
                raise Ambiguous
            declared = node.children_by_field_name('declarator')
            if not declared or node.child_by_field_name('value'):
                raise Ambiguous
            # No use sites in declarations (including initializers and array bounds).
            for item in declared:
                if item.type == 'init_declarator':
                    item = item.child_by_field_name('declarator')
                declare(declared_name(item), scope)
            allow = False
        elif kind == 'identifier' and allow and node.text in scope and len(scope) >= 2:
            sites.append((node.byte_range, tuple(scope.values()), list(scope).index(node.text)))
        for child in node.named_children:
            visit(child, scope, allow and kind not in SKIP_USES)

    scope = {}
    try:
        for param in declarator.child_by_field_name('parameters').named_children:
            if param.type == 'comment' or param.text == b'void':
                continue
            if param.type != 'parameter_declaration':
                raise Ambiguous
            declare(declared_name(param.child_by_field_name('declarator')), scope)
        visit(body, scope)
    except Ambiguous:
        return 'ambiguous', []
    return ('eligible' if sites else 'no_site'), sites


def aligned_sites(code, offsets, sites):
    # Tree-sitter counts UTF-8 bytes. Fast tokenizers return character offsets.
    chars = [0]
    for char in code:
        chars.append(chars[-1] + len(char.encode()))
    starts = {chars[a]: i for i, (a, b) in enumerate(offsets) if a < b}
    ends = {chars[b]: i + 1 for i, (a, b) in enumerate(offsets) if a < b}
    aligned = []
    for use, declarations, target in sites:
        if all(a in starts and b in ends for a, b in (use, *declarations)):
            aligned.append((starts[use[0]], ends[use[1]], [(starts[a], ends[b]) for a, b in declarations], target))
    return aligned
