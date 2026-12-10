from backend.ingestion.parser import chunk_file


def chunks_for(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return {c["symbol_name"]: c for c in chunk_file(path, name)}


def test_decorated_function_and_method_lines(tmp_path):
    source = (
        "import os\n\n"
        "@app.get('/x')\n"
        "def handler():\n"
        "    return 1\n\n"
        "class A:\n"
        "    def run(self):\n"
        "        pass\n"
    )
    chunks = chunks_for(tmp_path, "m.py", source)
    assert (chunks["handler"]["start_line"], chunks["handler"]["end_line"]) == (3, 5)
    assert (chunks["A.run"]["start_line"], chunks["A.run"]["end_line"]) == (8, 9)
    assert chunks["<module>"]["imports"] == "os"


def test_arrow_function(tmp_path):
    chunks = chunks_for(tmp_path, "m.js", "export const add = (a, b) => {\n  return a + b;\n};\n")
    assert (chunks["add"]["start_line"], chunks["add"]["end_line"]) == (1, 3)


def test_empty_file(tmp_path):
    assert chunks_for(tmp_path, "empty.py", "") == {}


def test_long_function_is_split(tmp_path):
    path = tmp_path / "long.py"
    path.write_text("def big():\n" + "    x = 1\n" * 200, encoding="utf-8")
    ranges = [(c["start_line"], c["end_line"]) for c in chunk_file(path, "long.py")]
    assert ranges == [(1, 150), (151, 201)]


def test_typescript_uses_windows(tmp_path):
    path = tmp_path / "m.ts"
    path.write_text("let a = 1\n" * 100, encoding="utf-8")
    ranges = [(c["start_line"], c["end_line"]) for c in chunk_file(path, "m.ts")]
    assert ranges == [(1, 60), (51, 100)]
