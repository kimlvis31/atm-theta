"""Research-only input preparation; this module never sends IPC requests."""
import json
import shlex
from pathlib import Path


MAX_INPUT_BYTES = 256 * 1024


def parseStart(line):
    """Keep Windows path separators intact, including inside quoted paths."""
    lexer = shlex.shlex(line, posix = False)
    lexer.whitespace_split = True
    lexer.commenters = ''
    words = list(lexer)
    words = [word[1:-1] if len(word) >= 2 and word[0] == word[-1] and word[0] in ('"', "'")
             else word for word in words]
    if len(words) < 2 or words[0].lower() not in ('simulation', 'training') or words[1] != 'start':
        return None
    kind, values = words[0].lower(), words[2:]
    if values[:1] == ['--file']:
        values = values[1:]
        if not values:
            raise ValueError('The --file option requires a JSON file name.')
    if len(values) > 1 or (values and values[0].startswith('--')):
        raise ValueError(f'Use {kind} start [--file NAME.json].')
    return kind, values[0] if values else None


def readInput(pathProject, kind, name):
    if kind not in ('simulation', 'training'):
        raise ValueError('Unknown research input type.')
    project = Path(pathProject).resolve(strict = True)
    base = (project / 'scripts' / 'research' / kind).resolve(strict = True)
    # A linked input directory must not redirect the allowed root outside the project.
    expected = project / 'scripts' / 'research' / kind
    if base != expected:
        raise ValueError('Research input directory must not contain symbolic links.')
    requested = Path(name)
    if requested.is_absolute():
        candidate = requested
    elif requested.parts[:3] == ('scripts', 'research', kind):
        candidate = project / requested
    else:
        candidate = base / requested
    resolved = candidate.resolve(strict = True)
    if not resolved.is_relative_to(base) or resolved.suffix.lower() != '.json' or not resolved.is_file():
        raise ValueError('Choose a JSON file inside scripts/research/' + kind + '/.')
    for component in (candidate, *candidate.parents):
        if component == base.parent:
            break
        if component.is_symlink() or (hasattr(component, 'is_junction') and component.is_junction()):
            raise ValueError('Research JSON input paths must not contain symbolic links or junctions.')
    # Resolve containment before opening, then bound the actual bytes read as well as stat size.
    if resolved.stat().st_size > MAX_INPUT_BYTES:
        raise ValueError('Research JSON input exceeds 256 KiB.')
    with resolved.open('rb') as source:
        raw = source.read(MAX_INPUT_BYTES + 1)
    if len(raw) > MAX_INPUT_BYTES:
        raise ValueError('Research JSON input exceeds 256 KiB.')
    try:
        data = json.loads(raw.decode('utf-8'), parse_constant = lambda value: _invalidConstant(),
                          object_pairs_hook = _uniqueFields)
    except (UnicodeError, ValueError, RecursionError):
        raise ValueError('Research input must be a valid UTF-8 JSON object.') from None
    if not isinstance(data, dict):
        raise ValueError('Research input must be a JSON object.')
    return data


def _invalidConstant():
    raise ValueError('Nonfinite JSON number')


def _uniqueFields(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError('Duplicate JSON field')
        result[name] = value
    return result
