"""
Check (and optionally install) the Python packages used in this project.

Usage, from the folder of the scripts:
    python check_and_update_packages.py            # check only, changes nothing
    python check_and_update_packages.py --install  # install the versions in requirements.txt

Run it inside the project's own environment (see README), not in Anaconda 'base':
the scripts need pandas 1.5.x, so upgrading pandas in a shared environment could
break them or other projects. The script refuses to install into 'base' unless
--force is given.
"""
import os
import platform
import re
import subprocess
import sys
from importlib import metadata

HERE = os.path.dirname(os.path.abspath(__file__))
REQ = os.path.join(HERE, 'requirements.txt')


def read_requirements(path):
    pins = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.split('#', 1)[0].strip()
            m = re.match(r'^([A-Za-z0-9_.\-]+)==([^\s;]+)$', line)
            if m:
                pins.append((m.group(1), m.group(2)))
    return pins


def installed_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def check(pins):
    print('Python      %s (%s)' % (platform.python_version(), sys.executable))
    env = os.environ.get('CONDA_DEFAULT_ENV', '(not a conda environment)')
    print('Environment %s' % env)
    ok_python = sys.version_info[:2] in [(3, 9), (3, 10), (3, 11)]
    if not ok_python:
        print('  WARNING: pandas 1.5.3 needs Python 3.9-3.11. Create the environment with python=3.11.')
    print('\n%-18s %-12s %-12s %s' % ('package', 'required', 'installed', 'status'))
    all_ok = ok_python
    for name, want in pins:
        have = installed_version(name)
        status = 'OK' if have == want else ('MISSING' if have is None else 'DIFFERENT')
        all_ok = all_ok and status == 'OK'
        print('%-18s %-12s %-12s %s' % (name, want, have or '-', status))
    return all_ok


def main():
    if not os.path.exists(REQ):
        sys.exit('requirements.txt not found next to this script: %s' % REQ)
    pins = read_requirements(REQ)
    all_ok = check(pins)
    if '--install' not in sys.argv:
        print('\nAll packages match requirements.txt.' if all_ok else
              '\nSome packages differ. Run again with --install to install the tested versions.')
        return
    if os.environ.get('CONDA_DEFAULT_ENV') == 'base' and '--force' not in sys.argv:
        sys.exit('\nRefusing to install into Anaconda "base". Create and activate the project '
                 'environment first (see README), or add --force.')
    print('\nInstalling the versions in requirements.txt ...')
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', REQ])
    print('\nRe-checking after install:')
    # re-run in a fresh interpreter so the new versions are read
    subprocess.call([sys.executable, os.path.abspath(__file__)])


if __name__ == '__main__':
    main()
