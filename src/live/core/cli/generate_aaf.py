"""Private, local-only activation-file wizard, also runnable without Live Core."""
import asyncio
from pathlib import Path
import sys


if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from live.core.cli.aaf import generateAAF
from live.core.cli.launch import identifier


_FAILURE_NOTICES = {
    'Use 1..100 letters, digits, underscores or hyphens for identifiers.':
        'Invalid account ID. Use 1..100 letters, digits, underscores or hyphens.',
    'Reserved filenames are not allowed.':
        'Invalid account ID. Reserved filenames are not allowed.',
    'Invalid account identifier':
        'Invalid account ID. Use 1..100 letters, digits, underscores or hyphens; reserved filenames are not allowed.',
    'Invalid activation password':
        'Invalid activation password. Enter valid UTF-8 text containing 1..72 bytes.',
    'Activation password must contain 1..72 UTF-8 bytes':
        'Invalid activation password length. Enter 1..72 UTF-8 bytes.',
    'API and secret keys must each contain 64 printable ASCII characters without spaces':
        'Invalid key format. API Key and Secret Key must each contain 64 printable ASCII characters without spaces.',
    'Unable to verify existing account credentials':
        'Existing account verification failed. Check the account type, existing password and local account database readability.',
    'Existing account is not an actual account':
        'Existing account verification failed. AAF generation requires an actual account.',
    'Existing account password verification failed':
        'Existing account verification failed. Check the existing account password.',
    'Unsafe activation file location':
        'AAF location rejected. Check that sys/data/common/aaf contains ordinary directories and files without links.',
    'Invalid activation file':
        'An existing AAF is invalid. Inspect sys/data/common/aaf before retrying.',
    'Activation file exceeds size limit':
        'An existing AAF exceeds the allowed size. Inspect sys/data/common/aaf before retrying.',
    'Activation directory exceeds entry limit':
        'The AAF directory exceeds the entry limit. Inspect sys/data/common/aaf before retrying.',
    'Activation directory exceeds generation entry limit':
        'The AAF directory has no room within the entry limit. Inspect sys/data/common/aaf before retrying.',
    'Existing activation timestamp prevents generation':
        'An existing AAF timestamp prevents generation. Inspect sys/data/common/aaf before retrying.',
    'Activation files changed during generation':
        'AAF files changed during generation. Inspect sys/data/common/aaf before retrying.',
    'No activation filename available':
        'No unused AAF filename is available. Inspect sys/data/common/aaf before retrying.',
    'Unable to generate local activation file':
        'AAF file generation failed. Check local storage availability and write permission for sys/data/common/aaf.',
    'Unable to remove activation staging file':
        'AAF staging cleanup failed. Inspect sys/data/common/aaf before retrying; a completed AAF may already exist.'}


def _failureNotice(error):
    # Match only known literal ValueError messages; arbitrary exception text is private.
    if type(error) is ValueError and len(error.args) == 1 and type(error.args[0]) is str:
        return _FAILURE_NOTICES.get(error.args[0], 'AAF generation failed.')
    return 'AAF generation failed.'


async def generatePrompt(pathProject, localID, ask, notify):
    """Collect private input without history and generate only after confirmation."""
    apiKey = secretKey = password = repeated = None
    generationStarted = False
    try:
        localID = identifier(localID)
        apiKey = await ask('API Key (hidden): ', secret = True)
        secretKey = await ask('Secret Key (hidden): ', secret = True)
        password = await ask('Activation password (hidden): ', secret = True)
        repeated = await ask('Confirm activation password (hidden): ', secret = True)
        if not isinstance(password, str) or password != repeated:
            notify('AAF generation rejected: passwords must match. No file was generated.')
            return None
        answer = await ask('Generate local AAF for ' + localID + '? [y/N]: ')
        if not isinstance(answer, str) or answer.strip().lower() not in ('y', 'yes'):
            notify('Canceled; no file was generated.')
            return None
        # Live Core's MAIN loop never performs password verification or encryption.
        generationStarted = True
        path = await asyncio.to_thread(generateAAF, pathProject, localID, password, apiKey, secretKey)
        notify('AAF generated: sys/data/common/aaf/' + path.name + '. No account was activated.\n'
               'First registration: account activate-aaf ' + localID + ' --register\n'
               'Existing account: account activate-aaf ' + localID + '\n'
               'Enter UID (first registration) and the same password at private prompts.')
        return path
    except (KeyboardInterrupt, EOFError, asyncio.CancelledError) as error:
        if generationStarted:
            notify('AAF generation interrupted after confirmation. File outcome is unknown; inspect sys/data/common/aaf before retrying. No account was activated.')
        else:
            notify('Canceled; no file was generated.')
        if isinstance(error, asyncio.CancelledError):
            raise
    except Exception as error:
        notify(_failureNotice(error) + ' No account was activated.')
    finally:
        apiKey = secretKey = password = repeated = None
    return None


def main(argv = None):
    """Standalone entry point: no core startup, IPC, networking or logging."""
    import getpass
    import os
    import warnings

    args = sys.argv[1:] if argv is None else argv
    usage = r'Usage: .venv-core\Scripts\python.exe -B src\live\core\cli\generate_aaf.py ID'
    if args in (['--help'], ['-h']):
        print(usage)
        print('Enter keys and password only at the private prompts. This creates an AAF; it does not activate an account.')
        return 0
    if len(args) != 1:
        print(usage)
        return 2
    try:
        localID = identifier(args[0])
    except (ValueError, TypeError):
        print('Invalid account ID. Use 1..100 letters, digits, underscores or hyphens; reserved filenames are not allowed.')
        return 2
    try:
        terminal = all(stream is not None and stream.isatty() and os.isatty(stream.fileno())
                       for stream in (sys.stdin, sys.stdout))
    except (AttributeError, OSError, ValueError):
        terminal = False
    if not terminal:
        print('AAF generation requires a real interactive terminal; redirected input/output is not supported.')
        return 2

    async def ask(label, secret = False):
        if secret:
            # getpass's echoing fallback is forbidden even if terminal handling fails.
            with warnings.catch_warnings():
                warnings.simplefilter('error', getpass.GetPassWarning)
                return getpass.getpass(label, stream = sys.stdout)
        return input(label)

    try:
        path = asyncio.run(generatePrompt(Path(__file__).resolve().parents[4], localID, ask, print))
    except (KeyboardInterrupt, EOFError):
        print('Canceled; no account was activated.')
        return 1
    except Exception:
        print('AAF generation failed; no account was activated.')
        return 1
    return 0 if path is not None else 1


if __name__ == '__main__':
    raise SystemExit(main())
