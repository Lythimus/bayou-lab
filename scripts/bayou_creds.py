#!/usr/bin/env python3
"""Credentials for the bayou plugins (bayou, bayou-lab, scp-civics).

Every script and skill looks keys up here, so a key is stored once and its value never has to pass
through Claude's context: a skill puts `$(python3 .../bayou_creds.py get NAME)` inside the command
that uses the key instead of reading the credentials file. First hit wins:

1. the environment variable of the same name;
2. the OS keyring, service "bayou": macOS Keychain, Windows Credential Manager, or a Secret Service
   keyring (GNOME Keyring, KWallet) on a Linux desktop. Reached through the `keyring` command
   (`uv tool install keyring` or `pipx install keyring`), else the `keyring` Python package;
3. the `NAME: value` lines of bayou-credentials.md in the Claude config folder (.claude in the
   home folder), or of the file $BAYOU_CREDENTIALS names.

Headless Linux, WSL and containers usually have no keyring, and there the file is the store. Set
BAYOU_KEYRING=0 to skip the keyring, or BAYOU_KEYRING_CMD to the `keyring` command's path when it is
neither on PATH nor in ~/.local/bin. Settings that are not secrets (hosts, paths, URLs, account
emails) always stay in the file, where shell scripts and copied templates such as campaign-site's
deploy.sh read them directly.

  bayou_creds.py get NAME [NAME ...] [--default VALUE]   value of the first NAME that is set
  bayou_creds.py env NAME [NAME ...]                     `export` lines for eval, for names that are set
  bayou_creds.py list                                    each name and where it is stored, never a value
  bayou_creds.py set NAME                                value from stdin; to the keyring if usable, else the file
  bayou_creds.py migrate [--dry-run] [--strip]           copy the file's values into the keyring

Standard library only, Python 3.8+. bayou-lab and scp-civics carry identical copies; keep them so.
"""
import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

SERVICE = "bayou"
NAME = re.compile(r"[A-Z][A-Z0-9_]+$")
# `NAME: value`, optionally as a list item or in backticks. Lower-case labels ("Token endpoint:")
# and URLs never match NAME, so they are left alone.
LINE = re.compile(r"^(\s*(?:[-*]\s+)?`?)([A-Za-z][A-Za-z0-9_ ]*?)(`?\s*:[ \t]*)(.*?)\s*$")
# Older entries that predate NAME: value lines, mapped to the names scripts ask for.
ALIASES = {"courtlistener token": "COURTLISTENER_TOKEN"}
SECTION_ALIASES = {"pacer": {"username": "PACER_USERNAME", "password": "PACER_PASSWORD"}}
# Template placeholders such as <key> and notes such as "(add when available)" or "(in keyring)".
STORED_ELSEWHERE = "(in keyring)"
SETTING = re.compile(r"(_URL|_ENDPOINT|_ROOT|_HOST|_EMAIL|_FORMAT|_SECRETS|_CACHE)$")
TIMEOUT = 20

_keyring_cache = {}


def credentials_path():
    path = os.environ.get("BAYOU_CREDENTIALS")
    return os.path.expanduser(path) if path else os.path.join(os.path.expanduser("~"), ".claude", "bayou-credentials.md")


def _clean(value):
    value = value.strip()
    if len(value) > 1 and value[0] == value[-1] and value[0] in "`'\"":
        value = value[1:-1].strip()
    if not value or value.startswith(("<", "(")):
        return None
    return value


def parse(text):
    """[(line_index, name, value, section)] for each entry; value None for a placeholder.

    Lines with other labels (an account's "Password:" or "Registration email:") come back with a
    name of None: they are notes for the user, and no script reads them.
    """
    out, section = [], ""
    for i, line in enumerate(text.splitlines()):
        if line.startswith("#"):
            section = line.lstrip("#").strip()
            continue
        m = LINE.match(line)
        if not m:
            continue
        label, value = m.group(2).strip(), _clean(m.group(4))
        name = label if NAME.match(label) else ALIASES.get(label.lower())
        for key, mapping in SECTION_ALIASES.items():
            if name is None and key in section.lower():
                name = mapping.get(label.lower())
        if name is None and (label.lower() in ("password", "username") or "email" in label.lower()):
            out.append((i, None, value, section + " / " + label))
        elif name:
            out.append((i, name, value, section))
    return out


def file_values(path=None):
    """{NAME: value} from the credentials file; the first entry for a name wins."""
    try:
        with open(path or credentials_path(), encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        return {}
    found = {}
    for _, name, value, _ in parse(text):
        if name and value is not None and name not in found:
            found[name] = value
    return found


def _keyring_cli():
    if os.environ.get("BAYOU_KEYRING", "1") == "0":
        return None
    if os.environ.get("BAYOU_KEYRING_CMD"):
        return os.environ["BAYOU_KEYRING_CMD"]
    found = shutil.which("keyring")
    if found:
        return found
    # uv and pipx put tools in ~/.local/bin on every OS, which shells started by Claude Code or a GUI
    # app often leave off PATH.
    home_bin = os.path.join(os.path.expanduser("~"), ".local", "bin")
    for name in ("keyring.exe", "keyring") if os.name == "nt" else ("keyring",):
        path = os.path.join(home_bin, name)
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


def _keyring_module():
    if os.environ.get("BAYOU_KEYRING", "1") == "0":
        return None
    try:
        import keyring
    except ImportError:
        return None
    return keyring


def keyring_backend():
    """A short description of the keyring in use, or None when there is none to use."""
    cli = _keyring_cli()
    if cli:
        try:
            r = subprocess.run([cli, "--list-backends"], capture_output=True, text=True, timeout=TIMEOUT)
        except (OSError, subprocess.SubprocessError):
            return None
        real = [ln.strip() for ln in r.stdout.splitlines()
                if ln.strip() and not re.search(r"fail\.Keyring|chainer|null\.Keyring", ln)]
        return ("keyring command: " + real[0]) if r.returncode == 0 and real else None
    mod = _keyring_module()
    if mod:
        try:
            kr = mod.get_keyring()
        except Exception:
            return None
        name = "%s.%s" % (type(kr).__module__, type(kr).__name__)
        return None if re.search(r"fail|null", name) else "keyring package: " + name
    return None


def keyring_get(name):
    if name in _keyring_cache:
        return _keyring_cache[name]
    value = None
    cli = _keyring_cli()
    if cli:
        try:
            r = subprocess.run([cli, "get", SERVICE, name], capture_output=True, text=True, timeout=TIMEOUT)
            if r.returncode == 0:
                value = r.stdout.rstrip("\r\n") or None
        except (OSError, subprocess.SubprocessError):
            pass
    else:
        mod = _keyring_module()
        if mod:
            try:
                value = mod.get_password(SERVICE, name) or None
            except Exception:
                pass
    _keyring_cache[name] = value
    return value


def keyring_set(name, value):
    """Store a value in the keyring. Raises RuntimeError when it can't."""
    cli = _keyring_cli()
    if cli:
        # On stdin, not in argv, so the value never shows in a process list.
        r = subprocess.run([cli, "set", SERVICE, name], input=value, capture_output=True, text=True,
                           timeout=TIMEOUT)
        if r.returncode != 0:
            raise RuntimeError((r.stderr.strip().splitlines() or ["keyring set failed"])[-1])
    else:
        mod = _keyring_module()
        if not mod:
            raise RuntimeError("no keyring command or package")
        try:
            mod.set_password(SERVICE, name, value)
        except Exception as e:
            raise RuntimeError(str(e))
    _keyring_cache.pop(name, None)


def lookup(name):
    """(value, source) for one name; (None, None) when it is not set anywhere."""
    v = os.environ.get(name)
    if v:
        return v, "environment"
    v = keyring_get(name)
    if v:
        return v, "keyring"
    v = file_values().get(name)
    if v:
        return v, "file"
    return None, None


def get(*names, default=None):
    """The value of the first name that is set, else default."""
    for name in names:
        v, _ = lookup(name)
        if v:
            return v
    return default


def template_names():
    """Names in bayou's credentials template, when this copy sits in the bayou repo."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "..", "bayou-credentials.example.md")
    try:
        with open(path, encoding="utf-8") as fh:
            return [n for _, n, _, _ in parse(fh.read()) if n]
    except OSError:
        return []


def _write_file(path, text):
    """Replace the file whole, keeping it private to the user."""
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".bayou-credentials.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def file_set(name, value, path=None):
    path = path or credentials_path()
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
    except FileNotFoundError:
        text = "# Bayou credentials\n\nSee bayou-credentials.example.md in the bayou plugin.\n"
    lines = text.splitlines()
    for i, n, _, _ in parse(text):
        if n == name:
            m = LINE.match(lines[i])
            lines[i] = m.group(1) + m.group(2) + m.group(3) + value
            break
    else:
        lines += ["", "%s: %s" % (name, value)]
    _write_file(path, "\n".join(lines) + "\n")


def cmd_get(a):
    v = get(*a.names, default=a.default)
    if v is None:
        sys.exit("bayou_creds: %s not set (environment, keyring or %s); see bayou-credentials.example.md"
                 % (" / ".join(a.names), credentials_path()))
    print(v)


def cmd_env(a):
    for name in a.names:
        v = get(name)
        if v is None:
            print("bayou_creds: %s not set" % name, file=sys.stderr)
        else:
            print("export %s=%s" % (name, shlex.quote(v)))


def cmd_list(a):
    backend = keyring_backend()
    print("keyring: %s" % (backend or "none usable"))
    print("file: %s%s" % (credentials_path(), "" if os.path.exists(credentials_path()) else " (missing)"))
    names = list(dict.fromkeys(template_names() + sorted(file_values())))
    for name in names:
        _, src = lookup(name)
        print("%-28s %s" % (name, src or "-"))
    if not backend:
        print("\n" + NO_KEYRING_HINT)


NO_KEYRING_HINT = ("No OS keyring found, so secrets are kept in the file. On macOS, Windows or a Linux desktop, "
                   "install the keyring command (`uv tool install keyring` or `pipx install keyring`), then run "
                   "`bayou_creds.py migrate` to move them into it. On headless Linux, WSL or a container the file "
                   "is the usual store.")


def is_setting(name):
    return bool(SETTING.search(name))


def cmd_set(a):
    if not NAME.match(a.name):
        sys.exit("bayou_creds: use an upper-case NAME such as CAMPD_API_KEY")
    value = sys.stdin.readline().strip() if not sys.stdin.isatty() else __import__("getpass").getpass(a.name + ": ")
    if not value:
        sys.exit("bayou_creds: empty value, nothing stored")
    if keyring_backend() and not a.file and not is_setting(a.name):
        keyring_set(a.name, value)
        if keyring_get(a.name) != value:
            sys.exit("bayou_creds: the keyring did not return what was stored")
        print("stored %s in the keyring" % a.name)
    else:
        file_set(a.name, value)
        print("stored %s in %s" % (a.name, credentials_path()))
        if not a.file and not is_setting(a.name) and os.environ.get("BAYOU_KEYRING", "1") != "0":
            print(NO_KEYRING_HINT, file=sys.stderr)


def cmd_migrate(a):
    backend = keyring_backend()
    if not backend:
        sys.exit("bayou_creds: no usable keyring here, so the file stays the store. Install the keyring "
                 "command (uv tool install keyring) on a machine with a desktop keyring.")
    path = credentials_path()
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        sys.exit("bayou_creds: no credentials file at %s" % path)
    print("keyring: " + backend)
    entries = parse(text)
    done, failed = set(), []
    for _, name, value, _ in entries:
        if not name or value is None or name in done:
            continue
        if is_setting(name):
            print("%-28s left in the file (a setting, not a secret)" % name)
            continue
        held = keyring_get(name)
        if held == value:
            print("%-28s already in the keyring" % name)
            done.add(name)
            continue
        if held and not a.force:
            print("%-28s keyring holds a different value; kept it (--force to overwrite)" % name)
            failed.append(name)
            continue
        if a.dry_run:
            print("%-28s would copy" % name)
            continue
        try:
            keyring_set(name, value)
        except RuntimeError as e:
            print("%-28s failed: %s" % (name, e))
            failed.append(name)
            continue
        if keyring_get(name) == value:
            print("%-28s copied" % name)
            done.add(name)
        else:
            print("%-28s copied but did not read back the same" % name)
            failed.append(name)
    notes = [s for _, n, v, s in entries if n is None and v is not None]
    if notes:
        print("\nNot copied, because no script reads them (account details for you): " + "; ".join(notes))
    if a.strip and not a.dry_run:
        if failed:
            sys.exit("bayou_creds: not stripping the file while %d name(s) failed" % len(failed))
        lines = text.splitlines()
        for i, name, value, _ in entries:
            if name in done and value is not None:
                m = LINE.match(lines[i])
                lines[i] = m.group(1) + m.group(2) + m.group(3) + STORED_ELSEWHERE
        _write_file(path, "\n".join(lines) + "\n")
        print("\nReplaced %d value(s) in %s with %s." % (len(done), path, STORED_ELSEWHERE))
    elif not a.dry_run and done:
        print("\nThe file still holds these values. Run again with --strip to replace them with %s."
              % STORED_ELSEWHERE)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("get", help="print the value of the first NAME that is set")
    g.add_argument("names", nargs="+")
    g.add_argument("--default")
    g.set_defaults(fn=cmd_get)
    e = sub.add_parser("env", help="print export lines for eval")
    e.add_argument("names", nargs="+")
    e.set_defaults(fn=cmd_env)
    sub.add_parser("list", help="names and where each is stored, never values").set_defaults(fn=cmd_list)
    s = sub.add_parser("set", help="store a value read from stdin")
    s.add_argument("name")
    s.add_argument("--file", action="store_true", help="write to the file even when a keyring is usable")
    s.set_defaults(fn=cmd_set)
    m = sub.add_parser("migrate", help="copy the file's values into the keyring")
    m.add_argument("--dry-run", action="store_true")
    m.add_argument("--strip", action="store_true", help="then replace the copied values in the file")
    m.add_argument("--force", action="store_true", help="overwrite a different value already in the keyring")
    m.set_defaults(fn=cmd_migrate)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
