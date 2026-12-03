import ast
import sys
from pathlib import Path


def loader():
    # Load only this pure helper: the real publisher's cloud/API imports need
    # not run to reproduce Python module path resolution.
    import importlib.util
    source=Path(__file__).resolve().parents[1]/'scripts/publish_paper_dashboard.py'
    tree=ast.parse(source.read_text())
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='load_renderer')
    module=ast.Module(body=[function],type_ignores=[])
    scope={'Path':Path,'importlib':__import__('importlib'),'__file__':str(source)}
    exec(compile(module,str(source),'exec'),scope)
    return scope['load_renderer']


def test_repeated_builds_keep_pinned_renderer_despite_project_fallback(tmp_path,monkeypatch):
    pinned=tmp_path/'release';fallback=tmp_path/'project/scripts'
    pinned.mkdir();fallback.mkdir(parents=True)
    p=pinned/'build_training_dashboard.py';p.write_text('SOURCE="pinned"\n')
    (fallback/'build_training_dashboard.py').write_text('SOURCE="obsolete"\n')
    monkeypatch.syspath_prepend(str(fallback))
    load=loader()
    assert load(p).SOURCE=='pinned'
    assert load(p).SOURCE=='pinned'
    assert str(fallback) in sys.path


def test_custom_runtime_keeps_lock_inside_requested_workspace(tmp_path):
    import importlib.util
    import pytest
    source=Path(__file__).resolve().parents[1]/'scripts/dashboard_snapshot_guard.py'
    spec=importlib.util.spec_from_file_location('publication_guard',source)
    guard=importlib.util.module_from_spec(spec);spec.loader.exec_module(guard)
    runtime=tmp_path/'runs/dashboard_runtime'
    handle=guard.acquire_publisher_lock(tmp_path/'read_only_project',runtime)
    assert (runtime/'dashboard_publisher.lock').is_file()
    assert not (tmp_path/'read_only_project').exists()
    with pytest.raises(RuntimeError): guard.acquire_publisher_lock(tmp_path,runtime)
    handle.close()
