"""Keep the Eden/GWT research mechanisms out of the default trainer.

Rounds 1-4 of ``docs/gwt_reuse_research.md`` found no mechanism that earned a place in
default training. The experiment scripts stay in ``scripts/`` so the reported runs can
be audited and reproduced, but neither ``adhara_core`` nor ``adhara_em`` nor the training
entry points may import them or expose their switches. These tests fail if someone wires
one of them in without revisiting that decision.
"""
import ast
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]

# Module names that belong to the experimental GWT/Eden mechanisms.
EXPERIMENT_MODULES = {
    "gwt_abstract_common",
    "gwt_round4_common",
    "gwt_delta",
    "bench_gwt_forge",
    "bench_gwt_hypothesis",
    "bench_gwt_confidence_gate",
    "bench_gwt_gate_panel",
    "bench_gwt_symbol_transfer",
    "bench_gwt_identity",
    "bench_gwt_inheritance_gate",
    "bench_gwt_sparse",
    "bench_gwt_replay",
    "bench_gwt_delta",
    "bench_gwt_inheritance_gate",
    "audit_gwt_abstract",
    "audit_gwt_round4",
    "replay",
}

# Training entry points and default trainer modules, relative to the repository root.
DEFAULT_TRAINING_FILES = (
    "scripts/train_srg.py",
    "scripts/train_adhara_em.py",
)


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                names.add(parts[-1])
                if parts[0] in {"adhara_core", "adhara_em", "scripts"} and len(parts) > 1:
                    names.add(parts[1])
        elif isinstance(node, ast.ImportFrom):
            parts = node.module.split(".") if node.module else []
            if node.level > 0 or (parts and parts[0] in {"adhara_core", "adhara_em", "scripts"}):
                for part in parts:
                    names.add(part)
                for alias in node.names:
                    names.add(alias.name)
    return names


def _package_sources(package: str) -> list[Path]:
    return sorted(p for p in (ROOT / package).glob("*.py") if p.is_file())


@pytest.mark.parametrize("path", _package_sources("adhara_core") + _package_sources("adhara_em"),
                         ids=lambda p: str(p.relative_to(ROOT)))
def test_library_does_not_import_research_mechanisms(path):
    imported = _imported_modules(path)
    overlap = imported & EXPERIMENT_MODULES
    assert not overlap, f"{path.relative_to(ROOT)} imports research-only mechanisms: {sorted(overlap)}"


@pytest.mark.parametrize("relative", DEFAULT_TRAINING_FILES)
def test_training_entry_points_do_not_import_research_mechanisms(relative):
    path = ROOT / relative
    assert path.is_file()
    imported = _imported_modules(path)
    overlap = imported & EXPERIMENT_MODULES
    assert not overlap, f"{relative} imports research-only mechanisms: {sorted(overlap)}"


def test_replay_memory_is_not_reexported_or_imported_by_trainer():
    init_tree = ast.parse((ROOT / "adhara_core/__init__.py").read_text(encoding="utf-8"))
    for node in ast.walk(init_tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[-1] != "replay", "adhara_core/__init__.py re-exports replay.py"
    assert "replay" not in _imported_modules(ROOT / "adhara_core/trainer.py")


def test_default_srg_config_has_no_research_flags():
    from adhara_core import SRGConfig

    fields = set(SRGConfig.__dataclass_fields__)
    forbidden = {name for name in fields if any(token in name for token in
                                               ("hypothesis", "surprise_forge", "forge_parent", "confidence_gate",
                                                "branch_room", "symbol_abstract", "panel_gate", "error_replay"))}
    assert not forbidden, f"SRGConfig carries research-only flags: {sorted(forbidden)}"


def test_research_scripts_stay_importable_and_out_of_git_work():
    # The scripts themselves are part of the repository (so audits can re-run), while raw
    # artefacts remain ignored. Check the ignore rule text rather than git at test time.
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "work/" in ignore
    for relative in ("scripts/gwt_abstract_common.py", "scripts/bench_gwt_forge.py",
                     "scripts/bench_gwt_hypothesis.py", "scripts/bench_gwt_confidence_gate.py",
                     "scripts/bench_gwt_gate_panel.py", "scripts/bench_gwt_symbol_transfer.py",
                     "scripts/bench_gwt_identity.py", "scripts/audit_gwt_abstract.py", "scripts/audit_gwt_round4.py"):
        assert (ROOT / relative).is_file(), f"missing {relative}; tests and auditors reference it"
