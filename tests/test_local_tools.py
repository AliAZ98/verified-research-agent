"""Local tools on small files made by the test: files, calculator, documents, SQL, data, charts, images, ML/CV."""

import json
import sqlite3

import pytest


def rel(path, settings):
    """Workspace-relative path, the way the agent passes it."""
    return str(path.relative_to(settings.workspace_dir)).replace("\\", "/")


def tool(registry, name):
    return registry.get(name).tool


# ---- files -------------------------------------------------------------------------------------------------------
def test_write_read_list_search_copy_move(registry, run_ctx, test_dir, settings):
    base = rel(test_dir, settings)
    assert "Wrote" in tool(registry, "write_file")(path=f"{base}/a.txt", content="alpha\nbeta\n")
    refused = str(tool(registry, "write_file")(path=f"{base}/a.txt", content="x"))
    assert refused.startswith("TOOL ERROR")  # no silent overwrite
    tool(registry, "write_file")(path=f"{base}/a.txt", content="gamma\n", append=True)
    assert "gamma" in tool(registry, "read_text_file")(path=f"{base}/a.txt")
    assert "a.txt" in tool(registry, "list_files")(path=base)
    assert "beta" in tool(registry, "search_files")(text="beta", path=base)
    assert "Created" in tool(registry, "make_directory")(path=f"{base}/made") or (test_dir / "made").is_dir()
    assert (test_dir / "made").is_dir()
    tool(registry, "copy_file")(source=f"{base}/a.txt", destination=f"{base}/b.txt")
    tool(registry, "move_file")(source=f"{base}/b.txt", destination=f"{base}/sub/c.txt")
    assert (test_dir / "sub" / "c.txt").exists() and not (test_dir / "b.txt").exists()


def test_calculator_is_safe(registry, run_ctx):
    calc = tool(registry, "calculate")
    assert "4" in calc(expression="2**2")
    assert "TOOL ERROR" in str(calc(expression="__import__('os').system('echo hi')"))
    assert "TOOL ERROR" in str(calc(expression="1/0"))


@pytest.fixture()
def python_tool_on(settings, monkeypatch):
    monkeypatch.setitem(settings.permissions, "execution", {"allow_python_tool": True})


def test_python_sandbox_runs_isolated_code(registry, run_ctx, python_tool_on):
    out = str(tool(registry, "run_python_sandboxed")(code="import os\nprint(6*7)\nprint(os.environ.get('HF_TOKEN'))",
                                                      timeout_seconds=20))
    assert "42" in out and "hf_" not in out


def test_python_sandbox_timeout(registry, run_ctx, python_tool_on):
    out = str(tool(registry, "run_python_sandboxed")(code="while True: pass", timeout_seconds=2))
    assert "stopped" in out.lower() or "time" in out.lower()


# ---- documents ---------------------------------------------------------------------------------------------------
def test_read_csv_json_and_markdown_report(registry, run_ctx, test_dir, settings):
    base = rel(test_dir, settings)
    (test_dir / "r.csv").write_text("model,dice\nunet,0.81\nmednext,0.84\n")
    assert "mednext" in tool(registry, "read_csv")(path=f"{base}/r.csv")
    (test_dir / "d.json").write_text(json.dumps({"a": {"b": [1, 2, 3]}}))
    assert "3" in tool(registry, "read_json")(path=f"{base}/d.json", json_path="a.b")
    (test_dir / "bad.json").write_text("{nope")
    assert str(tool(registry, "read_json")(path=f"{base}/bad.json")).startswith("TOOL ERROR")
    run_ctx.cite("https://arxiv.org/abs/2401.01234", "A paper", kind="paper")
    out = tool(registry, "generate_markdown_report")(title="Test report", body_markdown="Finding [S1].",
                                                     filename="pytest_report")
    report = next(settings.outputs_dir.rglob("pytest_report*.md"))
    text = report.read_text(encoding="utf-8")
    assert "Finding [S1]" in text and "arxiv.org/abs/2401.01234" in text
    report.unlink()


def test_read_document_with_markitdown(registry, run_ctx, test_dir, settings):
    pytest.importorskip("markitdown")
    (test_dir / "n.html").write_text("<h1>Method</h1><p>We train a U-Net.</p>")
    out = tool(registry, "read_document")(path_or_url=f"{rel(test_dir, settings)}/n.html")
    assert "U-Net" in out


def test_read_pdf(registry, run_ctx, test_dir, settings):
    pypdf = pytest.importorskip("pypdf")
    writer = pypdf.PdfWriter()
    writer.add_blank_page(200, 200)
    with open(test_dir / "blank.pdf", "wb") as f:
        writer.write(f)
    out = str(tool(registry, "read_pdf")(path_or_url=f"{rel(test_dir, settings)}/blank.pdf"))
    assert "1 page" in out or "page" in out.lower()


# ---- SQL -------------------------------------------------------------------------------------------------------
@pytest.fixture()
def db(test_dir, settings):
    path = test_dir / "exp.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE runs (name TEXT, dice REAL)")
    con.executemany("INSERT INTO runs VALUES (?,?)", [("unet", 0.81), ("mednext", 0.84)])
    con.commit()
    con.close()
    return rel(path, settings)


def test_sqlite_read_only(registry, run_ctx, db):
    assert "runs" in tool(registry, "sqlite_schema")(database_path=db)
    assert "mednext" in tool(registry, "sqlite_query")(database_path=db, sql="SELECT * FROM runs ORDER BY dice DESC")
    for sql in ("DELETE FROM runs", "DROP TABLE runs", "UPDATE runs SET dice=1", "ATTACH 'x.db' AS x",
                "SELECT 1; DELETE FROM runs"):
        assert str(tool(registry, "sqlite_query")(database_path=db, sql=sql)).startswith("TOOL ERROR"), sql
    assert "mednext" in tool(registry, "sqlite_query")(database_path=db, sql="SELECT name FROM runs")


# ---- data, charts --------------------------------------------------------------------------------------------
def test_describe_and_chart(registry, run_ctx, test_dir, settings):
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    (test_dir / "t.csv").write_text("epoch,loss,dice\n1,0.9,0.5\n2,0.6,0.7\n3,0.4,0.8\n")
    path = f"{rel(test_dir, settings)}/t.csv"
    assert "dice" in tool(registry, "describe_dataframe")(path=path)
    out = str(tool(registry, "create_chart")(path=path, chart_type="line", x="epoch", y="dice", title="pytest"))
    assert ".png" in out
    assert "mean" in tool(registry, "compute_statistics")(values="1,2,3,4").lower()
    log = str(tool(registry, "analyze_training_log")(path=path, metric="dice", mode="max"))
    assert "0.8" in log


# ---- images and ML/CV ------------------------------------------------------------------------------------------
def test_images_and_segmentation_metrics(registry, run_ctx, test_dir, settings):
    Image = pytest.importorskip("PIL.Image")
    a = Image.new("L", (10, 10), 0)
    b = Image.new("L", (10, 10), 0)
    for x in range(5):
        for y in range(10):
            a.putpixel((x, y), 255)
            b.putpixel((x, y), 255)
    b.putpixel((9, 9), 255)
    a.save(test_dir / "gt.png")
    b.save(test_dir / "pred.png")
    base = rel(test_dir, settings)
    assert "10" in tool(registry, "image_info")(path=f"{base}/gt.png")
    out = tool(registry, "compute_segmentation_metrics")(prediction_mask=f"{base}/pred.png",
                                                        ground_truth_mask=f"{base}/gt.png")
    assert "dice" in out.lower() and "0.99" in out


def test_classification_metrics(registry, run_ctx):
    out = tool(registry, "compute_classification_metrics")(y_true="0,1,1,0", y_pred="0,1,0,0")
    assert "0.75" in out


def test_gpu_tool_never_crashes(registry, run_ctx):
    out = str(tool(registry, "inspect_gpu")())
    assert out  # reports a GPU, or says that nvidia-smi is not available


def test_custom_example_tool(registry, run_ctx):
    out = tool(registry, "example_word_stats")(text="segmentation segmentation model", top_n=1)
    assert "segmentation" in out and "2" in out


# ---- a web page given to read_pdf ----------------------------------------------------------------------------------
def test_read_pdf_reads_a_web_page_as_a_web_page(registry, run_ctx, monkeypatch):
    import core.http as http
    from fakes import FakeResponse

    page = "<!DOCTYPE html><html><head><title>Trial results</title></head><body><article>%s</article></body></html>"
    monkeypatch.setattr(http, "request", lambda *a, **k: FakeResponse(200, (page % ("<p>The drug helped.</p>" * 30)).encode()))
    out = str(tool(registry, "read_pdf")(path_or_url="https://a.example/article", looking_for="drug"))
    assert "(web page, not a PDF)" in out and "The drug helped." in out and "--- page" not in out
    monkeypatch.setattr(http, "request", lambda *a, **k: FakeResponse(200, (page % "Log in").encode()))
    out = str(tool(registry, "read_pdf")(path_or_url="https://b.example/article"))
    assert out.startswith("TOOL ERROR") and "extract_webpage_content" in out
    monkeypatch.setattr(http, "request", lambda *a, **k: FakeResponse(200, b"plain bytes"))
    assert "Not a readable PDF" in str(tool(registry, "read_pdf")(path_or_url="https://c.example/article"))
