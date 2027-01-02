"""저장소 구조·보안·개인정보·의존 방향 가드 테스트."""
import ast
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / 'src'
TESTS_DIR = REPO_ROOT / 'tests'
ML_LIBS = {'torch', 'transformers', 'datasets'}
ENTRYPOINTS = {'make_dataset', 'train', 'solve'}


def _collect_imports(tree, top_level_only=False):
    modules = set()
    nodes = tree.body if top_level_only else ast.walk(tree)
    for node in nodes:
        if isinstance(node, ast.Import):
            modules.update(alias.name.split('.')[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split('.')[0])
    return modules


def test_notebook_has_no_personal_metadata():
    notebook_path = REPO_ROOT / 'notebooks' / 'original_colab_notebook.ipynb'
    raw = notebook_path.read_text(encoding='utf-8')
    assert 'displayName' not in raw
    assert 'userId' not in raw
    data = json.loads(raw)
    assert isinstance(data, dict)


def test_dependency_direction_and_no_unsafe_calls():
    for path in sorted(SRC_DIR.glob('*.py')):
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        stem = path.stem
        all_imports = _collect_imports(tree, top_level_only=False)
        top_imports = _collect_imports(tree, top_level_only=True)

        if stem == 'safe_expr':
            assert not (all_imports & (ENTRYPOINTS | {'problems'} | ML_LIBS)), path
        elif stem == 'problems':
            assert not (all_imports & (ENTRYPOINTS | ML_LIBS)), path
        elif stem in ENTRYPOINTS:
            assert not (all_imports & (ENTRYPOINTS - {stem})), path
            assert not (top_imports & ML_LIBS), path

        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert all(alias.name != 'sympify' for alias in node.names), f'{path}: sympify import'
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    assert node.func.id not in {'sympify', 'eval'}, f'{path}: {node.func.id}'
                elif isinstance(node.func, ast.Attribute):
                    # SymPy Poly.eval()은 허용하고, sympify 및 builtins.eval()만 금지합니다.
                    assert node.func.attr != 'sympify', f'{path}: sympify'
                    if node.func.attr == 'eval' and isinstance(node.func.value, ast.Name):
                        assert node.func.value.id not in {'builtins', '__builtins__'}, f'{path}: eval'


def test_python_files_under_600_lines():
    for directory in (SRC_DIR, TESTS_DIR):
        for path in sorted(directory.glob('*.py')):
            line_count = len(path.read_text(encoding='utf-8').splitlines())
            assert line_count <= 600, f'{path}: {line_count}줄'


def test_no_github_workflows_directory():
    assert not (REPO_ROOT / '.github' / 'workflows').exists()
