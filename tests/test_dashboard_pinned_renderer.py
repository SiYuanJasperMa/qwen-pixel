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
