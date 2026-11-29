"""The production branch's dependency scan (two-pass brief, Part W, W4): it audits the two
production locks only, and every advisory it ignores is named, with its reason, in the comment
of the same step. A new --ignore-vuln without a written reason fails here."""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKFLOW = os.path.join(ROOT, ".github", "workflows", "security-scanning.yml")


def _workflow():
    with open(WORKFLOW) as fh:
        return fh.read()


def _step(name):
    text = _workflow()
    start = text.index(f"- name: {name}")
    nxt = text.find("\n      - name:", start + 1)
    job_end = text.find("\n  secret-scan:", start)
    end = min(x for x in (nxt, job_end) if x != -1)
    block = text[start:end]
    comments = "\n".join(ln for ln in block.splitlines() if ln.strip().startswith("#"))
    ignores = re.findall(r"--ignore-vuln (\S+)", block)
    return block, comments, ignores


def _lock(name):
    with open(os.path.join(ROOT, name)) as fh:
        return [ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")]


def test_the_scan_runs_on_the_production_branch():
    assert re.search(r'^\s+- "production/\*\*"$', _workflow(), re.M)


def test_the_scan_audits_the_two_production_locks_and_not_mains():
    dep = _workflow().split("  secret-scan:")[0]
    assert "requirements-parakeet.txt" in dep and "requirements-decoder.txt" in dep
    assert not re.search(r"pip-audit -r requirements\.txt", dep)


STEPS = ("Audit the Parakeet lock", "Audit the decoder lock")


def test_every_ignore_is_named_with_its_reason_in_its_own_step():
    for name in STEPS:
        _block, comments, ignores = _step(name)
        assert ignores, name
        assert len(ignores) == len(set(ignores)), name
        for vuln in ignores:
            assert vuln in comments, f"{name}: {vuln} is ignored without a written reason"


def test_the_parakeet_audit_reads_torch_from_its_url_and_fails_if_that_breaks():
    block, _c, _i = _step("Audit the Parakeet lock")
    assert "grep -qE '^torch==[0-9.]+$' /tmp/parakeet-audit.txt" in block
    assert "pip-audit -r /tmp/parakeet-audit.txt --no-deps --disable-pip" in block
    (torch,) = [ln for ln in _lock("requirements-parakeet.txt") if ln.startswith("torch @")]
    rewritten = re.sub(r"^torch @ https://download\.pytorch\.org/whl/cu[0-9]+/torch-([0-9.]+)%2Bcu[0-9]+-.*$",
                       r"torch==\1", torch)
    assert rewritten == "torch==2.12.1"


def test_the_yanked_av_is_in_neither_production_lock():
    for name in ("requirements-parakeet.txt", "requirements-decoder.txt"):
        assert not [ln for ln in _lock(name) if re.match(r"av(==| @)", ln, re.I)], name
