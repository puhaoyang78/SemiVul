import re


VIEWS = ('whitespace', 'comments', 'trailing_comment')
PROTOCOL = 'fixed_byte_columns'
DIRECTIVE = re.compile(r'(?m)^[ \t\v\f]*(?:#|%:)')

# These cases require context beyond a standalone C/C++ function snippet.
UNSUPPORTED = re.compile(
    r'\\[ \t]*\n|\?\?|\r|\x00|\b(?:u8|[uUL])?R"'
    r"|(?<=[0-9A-Fa-f])'(?=[0-9A-Fa-f])"
    r'|\b(?:__builtin_COLUMN|__COLUMN__|__builtin_source_location|source_location)\b'
)
PARTS = re.compile(
    r'(?P<literal>"(?:\\[^\n]|[^"\\\n])*"|\'(?:\\[^\n]|[^\'\\\n])*\')'
    r'|(?P<comment>//[^\n]*|/\*[\s\S]*?\*/)'
    r'|(?P<spacing>[ \t]+)|(?P<incomplete>/\*|["\'])'
)


def equivalent_views(code):
    """Return fixed lexical views, or None for an unsupported snippet."""
    if DIRECTIVE.search(code) or UNSUPPORTED.search(code):
        return None
    pieces = {'whitespace': [], 'comments': []}
    end = 0
    for part in PARTS.finditer(code):
        text, kind = part.group(), part.lastgroup
        if kind == 'incomplete':
            return None
        prefix = code[end:part.start()]
        pieces['whitespace'].extend((prefix, text.replace('\t', ' ') if kind == 'spacing' else text))
        # Keep a token separator, physical lines and UTF-8 byte columns.
        blank = '\n'.join(' ' * len(line.encode()) for line in text.split('\n')) if kind == 'comment' else text
        pieces['comments'].extend((prefix, blank))
        end = part.end()
    views = {name: ''.join(parts) + code[end:] for name, parts in pieces.items()}
    if DIRECTIVE.search(views['comments']):
        return None
    # Append after the closing brace, leaving all existing token positions intact.
    views['trailing_comment'] = code + ' /* end of function */' if code.endswith('}') and end < len(code) else code
    return views


def input_prefix(tokens, width=512):
    """Keep the terminal separator when truncating a single CodeBERT sequence."""
    return tokens if len(tokens) <= width else [*tokens[:width - 1], tokens[-1]]
