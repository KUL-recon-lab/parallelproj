"""Convert the gallery examples (docs/examples) to Jupyter notebooks for Google Colab.

Uses sphinx-gallery's own converter (the same as the "Download Jupyter notebook"
links of the docs), with the setup cell of docs/colab.py as first cell. The
notebooks keep the folder structure of the examples:

    docs/examples/03_algorithms/00_run_mlem_osem.py
    -> <out-root>/<ref>/03_algorithms/00_run_mlem_osem.ipynb

CI (.github/workflows/colab_notebooks.yml) publishes them to the branch
colab-notebooks, from where the "Open in Colab" badges of the docs open them. By
default, the git ref and the pinned version follow from [project].version
(docs/colab.py: notebook_target): X.Y.Z -> <out-root>/vX.Y.Z (parallelproj==X.Y.Z),
X.Y.Z.devN -> <out-root>/main (parallelproj from the main branch).

The reST left in the text cells (roles, references, notes, badges) is converted
to Markdown with links into the documentation of the matching version.

Usage:
    python scripts/make_colab_notebooks.py --out-root nb          # nb/main or nb/vX.Y.Z
    # notebooks that install parallelproj (and download files) from another branch,
    # in nb/pr-123 (as CI does for pull requests):
    python scripts/make_colab_notebooks.py --out-root nb --ref my-branch --name pr-123

Needs sphinx-gallery (e.g. pixi run -e docs python scripts/make_colab_notebooks.py ...).
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DOCS = REPO / "docs"
EXAMPLES = DOCS / "examples"
SRC = REPO / "src"
sys.path.insert(0, str(DOCS))
import colab  # noqa: E402

# the gallery examples: files named NN_*.py (not the helper modules *_utils.py)
EXAMPLE_PATTERN = re.compile(r"^\d{2,3}_.*\.py$")


def rst_title(lines: list[str], start: int = 0) -> str | None:
    """first section title (a line followed by an underline of = - ~ ^) from line start on"""
    for i in range(start, len(lines) - 1):
        if lines[i].strip() and re.fullmatch(r"([=\-~^\"'`#*+])\1{2,}", lines[i + 1].strip()):
            return lines[i].strip()
    return None


class PythonObjects:
    """Where the API docs document a Python object: index of the classes and
    functions of src/parallelproj (from the source, no import) and of the API
    pages that document each module (``.. automodule::`` in docs/api*.rst)."""

    def __init__(self):
        self.pages = {}  # module -> page (e.g. "api_io")
        for rst in DOCS.glob("api*.rst"):
            for m in re.finditer(r"^\.\. automodule:: ([\w.]+)", rst.read_text(), re.M):
                self.pages[m.group(1)] = rst.stem
        self.names = {}  # short name -> module, for "Name" and ".Name"
        for py in sorted(SRC.rglob("*.py")):
            module = ".".join(py.relative_to(SRC).with_suffix("").parts).removesuffix(".__init__")
            if module not in self.pages:
                continue
            for node in ast.parse(py.read_text()).body:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and not node.name.startswith("_"):
                    self.names.setdefault(node.name, module)

    def url(self, docs_url: str, target: str, kind: str) -> str | None:
        """URL of the documentation of target (as written in a role), or None"""
        target = target.lstrip("~.")
        if kind == "mod":
            page = self.pages.get(target)
            return f"{docs_url}/{page}.html#module-{target}" if page else None
        if target.startswith("parallelproj."):
            full = target
        elif target.split(".")[0] in self.names:
            full = f"{self.names[target.split('.')[0]]}.{target}"
        else:
            return None
        for module in sorted(self.pages, key=len, reverse=True):  # longest module prefix
            if full.startswith(module + "."):
                return f"{docs_url}/{self.pages[module]}.html#{full}"
        return None


class RstToMarkdown:
    """Converts the reST that sphinx-gallery's notebook converter leaves in the
    markdown cells to Markdown with links into the documentation of the matching
    version."""

    def __init__(self, docs_url: str, raw_url: str):
        self.docs_url = docs_url  # e.g. https://parallelproj.readthedocs.io/en/latest
        self.raw_url = raw_url  # e.g. https://raw.githubusercontent.com/<repo>/<ref>/docs
        self.objects = PythonObjects()
        self.labels = {}  # label -> (url, title)
        for rst in DOCS.rglob("*.rst"):
            if "_build" in rst.parts or "auto_examples" in rst.parts:
                continue
            lines = rst.read_text().splitlines()
            page = rst.relative_to(DOCS).with_suffix(".html").as_posix()
            for i, line in enumerate(lines):
                m = re.fullmatch(r"\.\. _([\w-]+):", line.strip())
                if m:
                    self.labels[m.group(1)] = (f"{docs_url}/{page}#{m.group(1)}", rst_title(lines, i + 1))

    def doc(self, target: str) -> tuple[str, str]:
        path = target.lstrip("/")
        rst = DOCS / f"{path}.rst"
        title = rst_title(rst.read_text().splitlines()) if rst.exists() else None
        return f"{self.docs_url}/{path}.html", title or path

    def ref(self, label: str) -> tuple[str, str]:
        m = re.fullmatch(r"sphx_glr_auto_examples_(\d+_[a-z]+(?:_[a-z]+)*?)_(\d+_\w+)\.py", label)
        if m:  # another gallery example
            for sec in sorted(p.name for p in EXAMPLES.iterdir() if p.is_dir()):
                if label.startswith(f"sphx_glr_auto_examples_{sec}_"):
                    name = label.removeprefix(f"sphx_glr_auto_examples_{sec}_").removesuffix(".py")
                    src = EXAMPLES / sec / f"{name}.py"
                    title = rst_title(src.read_text().split('"""')[1].splitlines()) if src.exists() else name
                    return f"{self.docs_url}/auto_examples/{sec}/{name}.html", title or name
        return self.labels.get(label, (f"{self.docs_url}/search.html?q={label}", label))

    def __call__(self, md: str) -> str:
        def role(m):  # groups: 1 role, 2 content, 3 explicit title, 4 explicit target
            kind, text = m.group(1), m.group(2)
            title, target = (m.group(3), m.group(4)) if m.group(4) else (None, text)
            if kind == "math":
                return f"${text}$"
            if kind.startswith("bdg"):  # sphinx-design badges
                return f"`{text}`"
            if kind.startswith("footcite"):
                return "[" + ", ".join(k.strip() for k in text.split(",")) + "]"
            if kind in ("doc", "ref"):
                url, default = self.doc(target) if kind == "doc" else self.ref(target)
                return f"[{title or default}]({url})"
            shown = title or (target.lstrip("~").split(".")[-1] if target.startswith("~") else target.lstrip("."))
            if kind in ("meth", "func"):
                shown += "()" if not title else ""
            url = self.objects.url(self.docs_url, target, kind)
            return f"[`{shown}`]({url})" if url else f"`{shown}`"

        md = re.sub(r":([\w-]+(?::\w+)?):`(([^`<]*?)\s*<([^`>]+)>|[^`]+)`", role, md)
        md = re.sub(r"`([^`<]+?)\s*<(https?://[^>]+)>`__?", r"[\1](\2)", md)  # external links
        md = re.sub(r"(?<!`)``([^`]+?)``(?!`)", r"`\1`", md)  # inline literals (not code fences)
        md = self._directives(md)
        md = re.sub(r"(\S)\s*::\n", r"\1:\n", md)  # "text ::" literal-block markers
        return md

    @staticmethod
    def _block(lines: list[str], i: int, indent: str) -> tuple[list[str], int]:
        """the indented body of a directive starting at line i"""
        body = []
        while i < len(lines) and (not lines[i].strip() or len(lines[i]) - len(lines[i].lstrip()) > len(indent)):
            body.append(lines[i])
            i += 1
        while body and not body[-1].strip():
            body.pop()
        n = min((len(b) - len(b.lstrip()) for b in body if b.strip()), default=0)
        return [b[n:] for b in body], i

    def _directives(self, md: str) -> str:
        out, lines, i = [], md.split("\n"), 0
        while i < len(lines):
            m = re.fullmatch(r"(\s*)\.\. ([\w-]+)::\s*(.*)", lines[i])
            if not m:
                out.append(lines[i])
                i += 1
                continue
            indent, kind, arg = m.groups()
            body, i = self._block(lines, i + 1, indent)
            if kind == "math":
                out += [f"{indent}$$ " + " ".join(b.strip() for b in body if b.strip()) + " $$", ""]
            elif kind in ("note", "tip", "important", "warning", "hint", "seealso"):
                label = "See also" if kind == "seealso" else kind.capitalize()
                out += [f"{indent}> **{label}:** " + (body[0] if body else "")]
                out += [f"{indent}> {b}" if b.strip() else f"{indent}>" for b in body[1:]]
                out.append("")
            elif kind in ("figure", "image"):
                alt = next((b.split(":alt:", 1)[1].strip() for b in body if b.strip().startswith(":alt:")), "")
                caption = " ".join(b.strip() for b in body if b.strip() and not b.strip().startswith(":"))
                url = f"{self.raw_url}/{arg.lstrip('/')}" if arg.startswith("/") else arg
                out += [f"![{alt}]({url})", ""] + ([f"*{caption}*", ""] if caption else [])
            elif kind in ("footbibliography", "rubric"):
                out += [f"**{arg}**", ""] if arg else []
            else:  # unknown directive: keep its text
                out += [f"{indent}{b}" for b in body] + [""]
        return "\n".join(out)


# code only for the docs build / for running from the source tree: ignore blocks and
# sphinx-gallery config comments (e.g. "# sphinx_gallery_thumbnail_number = ...")
IGNORE_BLOCK = re.compile(r"^# sphinx_gallery_start_ignore\n.*?^# sphinx_gallery_end_ignore\n?"
                          r"|^# sphinx_gallery_\w+ = [^\n]*\n?", re.M | re.S)


def convert(src: Path, dst: Path, gallery_conf: dict, rst2md: RstToMarkdown) -> None:
    from sphinx_gallery.notebook import jupyter_notebook, save_notebook
    from sphinx_gallery.py_source_parser import split_code_and_text_blocks

    _, blocks = split_code_and_text_blocks(str(src))
    # convert the reST of the text blocks first: sphinx-gallery's own converter turns
    # references into plain literals and notes into HTML (no Markdown inside on Colab)
    blocks = [
        b._replace(content=rst2md(b.content)) if b.type == "text" else b for b in blocks
    ]
    nb = jupyter_notebook(blocks, gallery_conf, str(dst.parent))
    for cell in nb["cells"][1:]:
        if cell["cell_type"] == "code":
            text = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
            cell["source"] = IGNORE_BLOCK.sub("", text).lstrip("\n")
    # Colab: offer a GPU runtime when opening the notebook (the CPU works as well)
    nb["metadata"]["accelerator"] = "GPU"
    nb["metadata"]["colab"] = {"provenance": [], "gpuType": "T4"}
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_notebook(nb, str(dst))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-root", type=Path, required=True,
                        help="output root; the notebooks are written to <out-root>/<ref>")
    parser.add_argument("--ref", help="git ref of parallelproj and the files (default: from the version)")
    parser.add_argument("--version", help="pinned version (default: from the version; 'none': from the git ref)")
    parser.add_argument("--name", help="output folder in <out-root> (default: the ref), e.g. pr-123")
    args = parser.parse_args()

    ref, version = colab.notebook_target()
    ref = args.ref or ref
    if args.version:
        version = None if args.version == "none" else args.version
    out = args.out_root / (args.name or ref)
    print(f"notebooks for ref {ref}, parallelproj {'==' + version if version else 'from git ' + ref}")

    from sphinx_gallery.gen_gallery import DEFAULT_GALLERY_CONF

    gallery_conf = copy.deepcopy(DEFAULT_GALLERY_CONF)
    gallery_conf["src_dir"] = str(DOCS)

    docs_version = ref if re.fullmatch(r"v\d+\.\d+\.\d+\w*", ref) else "latest"  # branches: latest
    rst2md = RstToMarkdown(f"https://parallelproj.readthedocs.io/en/{docs_version}",
                           f"https://raw.githubusercontent.com/{colab.REPO}/{ref}/docs")

    sources = sorted(p for p in EXAMPLES.glob("*/*.py") if EXAMPLE_PATTERN.match(p.name))
    if not sources:
        sys.exit(f"no examples found in {EXAMPLES}")
    for src in sources:
        section = src.parent.name
        gallery_conf["first_notebook_cell"] = colab.setup_cell(ref, version, section)
        dst = out / src.relative_to(EXAMPLES).with_suffix(".ipynb")
        convert(src, dst, gallery_conf, rst2md)
        # sanity check: valid JSON, setup cell first
        nb = json.loads(dst.read_text())
        assert "parallelproj" in "".join(nb["cells"][0]["source"]), dst
        print(f"{src.relative_to(REPO)} -> {dst} ({len(nb['cells'])} cells)")
    print(f"\n{len(sources)} notebooks in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
