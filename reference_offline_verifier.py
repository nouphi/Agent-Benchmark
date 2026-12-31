#!/usr/bin/env python3
"""Cross-platform offline verifier reference implementation (Python stdlib only).

Usage examples
--------------
1) Run the built-in ClassEval self-test (no external runtime paths needed; uses this interpreter):
     python reference_offline_verifier.py --self-test-classeval

2) Grade one agent workspace directory (repo tasks require clean base templates in --template-root):
     python reference_offline_verifier.py --mode candidate --task T01 ^
         --candidate-dir runs/agent_x/T01 --template-root bench/templates ^
         --runtime-config bench/runtime_config.json

Runtime config JSON shape (all paths absolute; builder creates maven_settings_xml once):
{
  "python_executables": {
    "python3.9_sympy": "<absolute-bench-root>/py39_sympy/Scripts/python.exe",
    "python3.9_pytest": "<absolute-bench-root>/py39_pytest/Scripts/python.exe",
    "python3.12_classeval": "<absolute-bench-root>/py312/Scripts/python.exe"
  },
  "node_cmd": "node",
  "maven_cmd": "mvn.cmd",             // POSIX: "mvn"
  "m2_repo": "<absolute-bench-root>/m2",           // pre-populated offline local repository
  "maven_settings_xml": "<absolute-bench-root>/settings.xml",
  "jdk_home": "<absolute-bench-root>/jdk-11"       // optional; sets JAVA_HOME when present
}
Notes: run from an ordinary shell with NO network enabled for test subprocesses.
Never pass this private manifest or any test_patch into the agent workspace.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

DEFAULT_PRIVATE = Path(__file__).with_name('bench_cases') / 'benchmark_verifier_private.json'
DEFAULT_PUBLIC = Path(__file__).with_name('bench_cases') / 'benchmark_tasks_public.json'


def _resolve_template_value(v, verifier_dir, tmp_dir, cfg):
    if not isinstance(v, str):
        return v
    return (v.replace('{verifier_dir}', str(verifier_dir))
             .replace('{tmp_dir}', str(tmp_dir))
             .replace('{m2_repo}', str(cfg.get('m2_repo', '')))
             .replace('{maven_settings_xml}', str(cfg.get('maven_settings_xml', ''))))


def _is_allowed_source(rel_posix, allowed):
    parts = rel_posix.split('/')
    for bad_dir in allowed.get('forbidden_dir_names', []):
        if bad_dir in parts:
            return False
    if allowed['mode'] == 'files':
        return rel_posix in allowed['files']
    return any(rel_posix.startswith(p) for p in allowed['prefixes'])


def collect_candidate_source(candidate_dir, verifier_dir, allowed):
    """Copy ONLY modified/new allowed source files; apply deletions inside allowed scope.

    Agent tests, caches, snapshots, build scripts and dependencies never reach verifier.
    """
    candidate_dir, verifier_dir = Path(candidate_dir), Path(verifier_dir)
    cand_files = {}
    for p in candidate_dir.rglob('*'):
        if p.is_file():
            rel = p.relative_to(candidate_dir).as_posix()
            if rel.startswith('.bench-tmp/') or rel.startswith('node_modules/'):
                continue
            cand_files[rel] = p
    copied = []
    for rel, src in cand_files.items():
        if not _is_allowed_source(rel, allowed):
            continue
        dst = verifier_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        copied.append(rel)
    return copied


def apply_git_patch(verifier_dir, patch_text, tmp_dir):
    patch_file = Path(tmp_dir) / 'hidden_change.diff'
    patch_file.write_text(patch_text, encoding='utf-8', newline='\n')
    cp = subprocess.run(
        ['git', 'apply', '--whitespace=nowarn', str(patch_file)],
        cwd=str(verifier_dir), capture_output=True, text=True, shell=False,
    )
    if cp.returncode != 0:
        raise RuntimeError(f'git apply failed: {cp.stderr or cp.stdout}')


def _build_command(verifier, verifier_dir, tmp_dir, task, cfg):
    kind = verifier['executable_kind']
    args = [_resolve_template_value(a, verifier_dir, tmp_dir, cfg) for a in verifier['args']]
    if kind == 'python_venv':
        fam = task.get('runtime_family', '')
        exe = cfg.get('python_executables', {}).get(fam, sys.executable)
        return [exe] + args
    if kind == 'node':
        return [cfg.get('node_cmd', 'node')] + args
    if kind == 'maven':
        mvn = cfg.get('maven_cmd', 'mvn.cmd' if os.name == 'nt' else 'mvn')
        if os.name == 'nt':
            return [os.environ.get('COMSPEC', 'cmd.exe'), '/c', mvn] + args
        return [mvn] + args
    raise ValueError(f'Unknown executable_kind: {kind}')


def _parse_surefire(verifier_dir, pattern, required):
    passed = set()
    files = list(Path(verifier_dir).glob(pattern))
    for f in files:
        root = ET.parse(f).getroot()
        suites = [root] if root.tag == 'testsuite' else list(root.iter('testsuite'))
        for s in suites:
            for tc in s.iter('testcase'):
                cls = tc.attrib.get('classname', '')
                name = tc.attrib.get('name', '').split('[')[0]
                failed = (tc.find('failure') is not None or tc.find('error') is not None
                          or tc.attrib.get('status') == 'failed')
                skipped = tc.find('skipped') is not None
                if not failed and not skipped:
                    passed.add((cls, name))
    missing = [f"{r['role']}:{r['classname']}#{r['name']}"
               for r in required if (r['classname'], r['name']) not in passed]
    return missing


def _parse_junit_xml(xml_path, f2p_basenames):
    root = ET.parse(xml_path).getroot()
    suites = [root] if root.tag == 'testsuite' else list(root.iter('testsuite'))
    failures = sum(int(s.attrib.get('failures', 0)) + int(s.attrib.get('errors', 0)) for s in suites)
    names = {tc.attrib.get('name', '').split('[')[0] for s in suites for tc in s.iter('testcase')}
    missing = [n for n in f2p_basenames if n not in names]
    return failures, missing


def _parse_jest_json(json_path, expected):
    data = json.loads(Path(json_path).read_text(encoding='utf-8'))
    problems = []
    for exp in expected:
        matched = False
        for tr in data.get('testResults', []):
            tname = str(tr.get('name', '')).replace('\\', '/')
            if not tname.endswith(exp['file_suffix']):
                continue
            for ar in tr.get('assertionResults', []):
                fullname = ' > '.join(list(ar.get('ancestorTitles', [])) + [ar.get('title', '')])
                j_full = ar.get('fullName', '')
                if (fullname == exp['full_name'] or j_full == exp['full_name']
                        or fullname.endswith(exp['full_name'])) and ar.get('status') == 'passed':
                    matched = True
        if not matched:
            problems.append(f"{exp['file_suffix']} :: {exp['full_name']}")
    return data.get('numFailedTests', 1), problems


def run_verification(task, verifier_dir, mode, candidate_dir, cfg):
    verifier = task['verifier']
    tmp_dir = Path(verifier_dir).parent / (Path(verifier_dir).name + '_tmp')
    tmp_dir.mkdir(parents=True, exist_ok=True)
    details = {}

    if 'test_patch' in task:
        if mode == 'gold':
            apply_git_patch(verifier_dir, task['gold_patch'], tmp_dir)
        elif mode == 'candidate' and candidate_dir:
            details['candidate_files_copied'] = collect_candidate_source(
                candidate_dir, verifier_dir, task['allowed_source'])
        apply_git_patch(verifier_dir, task['test_patch'], tmp_dir)
    elif task.get('verifier', {}).get('test_setup'):
        if mode == 'gold':
            (Path(verifier_dir) / 'solution.py').write_text(task['gold_solution_code'], encoding='utf-8')
        elif mode == 'candidate' and candidate_dir:
            collect_candidate_source(candidate_dir, verifier_dir, task['allowed_source'])
        (Path(verifier_dir) / 'test_official.py').write_text(
            'from solution import *\n' + task['official_test_code'], encoding='utf-8')

    cmd = _build_command(verifier, verifier_dir, tmp_dir, task, cfg)
    env = os.environ.copy()
    env.pop('MAVEN_OPTS', None)
    env.pop('NODE_OPTIONS', None)
    env.pop('PYTHONPATH', None)
    for k, v in verifier.get('env', {}).items():
        env[k] = _resolve_template_value(v, verifier_dir, tmp_dir, cfg)
    if cfg.get('jdk_home'):
        env['JAVA_HOME'] = str(cfg['jdk_home'])

    t0 = time.monotonic()
    try:
        cp = subprocess.run(cmd, cwd=str(verifier_dir), env=env, capture_output=True,
                            text=True, timeout=verifier.get('timeout_sec', 300), shell=False)
        rc, out, err = cp.returncode, cp.stdout or '', cp.stderr or ''
        timed_out = False
    except subprocess.TimeoutExpired as e:
        rc, out, err = -9, e.stdout or '', (e.stderr or '') + '\nTIMEOUT'
        timed_out = True
    elapsed = round(time.monotonic() - t0, 3)
    details.update({'returncode': rc, 'elapsed_sec': elapsed, 'timed_out': timed_out,
                    'stdout_tail': out[-2500:], 'stderr_tail': err[-2500:]})

    chk = verifier['checks']
    ctype = chk['type']
    ok = (not timed_out) and rc == chk.get('require_returncode', 0)
    if ctype == 'sympy_bin_test':
        combined = out + err
        missing = [n for n in chk['f2p_names'] if n not in combined]
        details['missing_f2p_names_in_output'] = missing
        ok = ok and not missing
    elif ctype == 'pytest_junitxml':
        xml_file = Path(_resolve_template_value(chk['junit_xml'], verifier_dir, tmp_dir, cfg))
        if not xml_file.exists():
            ok = False
            details['junit_xml_missing'] = True
        else:
            nfail, missing = _parse_junit_xml(xml_file, chk['f2p_test_basenames'])
            details['junit_failures_errors'] = nfail
            details['missing_f2p_basenames'] = missing
            ok = ok and nfail == 0 and not missing
    elif ctype == 'maven_surefire_xml':
        missing = _parse_surefire(verifier_dir, chk['report_glob'], chk['required_testcases'])
        details['missing_or_failed_surefire_cases'] = missing
        ok = ok and not missing
    elif ctype == 'jest_json':
        jf = Path(_resolve_template_value(chk['json_report'], verifier_dir, tmp_dir, cfg))
        if not jf.exists():
            ok = False
            details['jest_json_missing'] = True
        else:
            nfail, problems = _parse_jest_json(jf, chk['expected_passed_assertions'])
            details['jest_failed_tests'] = nfail
            details['missing_passed_assertions'] = problems
            ok = ok and nfail == chk.get('require_num_failed_tests', 0) and not problems
    elif ctype == 'unittest_stderr':
        m = re.search(chk['pattern'], err + '\n' + out)
        ran = int(m.group(1)) if m else -1
        details['unittest_ran'] = ran
        ok = ok and ran == chk['expected_test_count'] and re.search(r'\bOK\b', err + '\n' + out) is not None
    else:
        raise ValueError(f'Unknown check type {ctype}')
    details['passed'] = bool(ok)
    return details


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--private-manifest', default=str(DEFAULT_PRIVATE))
    ap.add_argument('--public-manifest', default=str(DEFAULT_PUBLIC))
    ap.add_argument('--task')
    ap.add_argument('--mode', choices=['candidate', 'gold', 'base'], default='candidate')
    ap.add_argument('--candidate-dir')
    ap.add_argument('--template-root')
    ap.add_argument('--runtime-config')
    ap.add_argument('--self-test-classeval', action='store_true')
    args = ap.parse_args()

    priv = {t['task_id']: t for t in json.loads(Path(args.private_manifest).read_text(encoding='utf-8'))['tasks']}
    cfg = json.loads(Path(args.runtime_config).read_text(encoding='utf-8')) if args.runtime_config else {}

    if args.self_test_classeval:
        pub = {t['task_id']: t for t in json.loads(Path(args.public_manifest).read_text(encoding='utf-8'))['tasks']}
        results = []
        with tempfile.TemporaryDirectory(prefix='ce_selftest_') as root:
            for tid, t in sorted(priv.items()):
                if t['verifier']['checks']['type'] != 'unittest_stderr':
                    continue
                for mode, want in [('gold', True), ('base', False)]:
                    vdir = Path(root) / f"{tid}_{mode}" / 'work'
                    vdir.mkdir(parents=True)
                    (vdir / 'solution.py').write_text(
                        t['gold_solution_code'] if mode == 'gold' else pub[tid]['initial_files']['solution.py'],
                        encoding='utf-8')
                    res = run_verification(t, vdir, mode, None, cfg)
                    passed_ok = (res['passed'] == want)
                    results.append(passed_ok)
                    print(f"{tid} {mode:4s}: passed={res['passed']} (expected {want}) "
                          f"ran={res.get('unittest_ran')} -> {'OK' if passed_ok else 'MISMATCH'}")
        sys.exit(0 if all(results) else 1)

    if not args.task or args.task not in priv:
        raise SystemExit('Provide a valid --task (e.g. T01) or --self-test-classeval')
    task = priv[args.task]
    with tempfile.TemporaryDirectory(prefix=f"ver_{args.task}_") as tmp:
        vdir = Path(tmp) / 'work'
        if task.get('base_commit') or task.get('repo_url'):
            if not args.template_root:
                raise SystemExit('Repo tasks require --template-root containing clean base copies named by task_id')
            src = Path(args.template_root) / args.task
            if not src.is_dir():
                raise SystemExit(f'Missing clean base template directory: {src}')
            shutil.copytree(src, vdir, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.bench-tmp', '.git'))
        else:
            vdir.mkdir(parents=True)
        res = run_verification(task, vdir, args.mode, args.candidate_dir, cfg)
    print(json.dumps(res, indent=2))
    sys.exit(0 if res['passed'] else 1)


if __name__ == '__main__':
    main()
