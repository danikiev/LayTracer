# -*- coding: utf-8 -*-
import sys
import os
import datetime
from pathlib import Path
from importlib.metadata import version as pkg_version
from importlib.metadata import PackageNotFoundError
from sphinx_gallery.sorting import ExampleTitleSortKey
import plotly.io as pio
from plotly.io.base_renderers import MimetypeRenderer


class SphinxGalleryNoMathJaxRenderer(MimetypeRenderer):
    """Plotly's ``sphinx_gallery`` renderer, without its MathJax script.

    Plotly adds its own MathJax script to each figure. On a page with
    equations, it conflicts with the MathJax of ``sphinx.ext.mathjax``, and
    the equations do not show. The figures of LayTracer have no LaTeX text.
    The other options are those of Plotly's renderer.
    """

    def to_mimebundle(self, fig_dict):
        html = pio.to_html(
            fig_dict,
            auto_play=False,
            include_plotlyjs="cdn",
            include_mathjax=False,
            full_html=False,
            default_width="100%",
            default_height=525,
            validate=False,
        )
        return {"text/html": html}


pio.renderers["sphinx_gallery_no_mathjax"] = SphinxGalleryNoMathJaxRenderer()
pio.renderers.default = "sphinx_gallery_no_mathjax"

DOCS_SOURCE = Path(__file__).resolve().parent
PROJECT_ROOT = DOCS_SOURCE.parents[1]

# Sphinx needs to be able to import the package
sys.path.insert(0, str(DOCS_SOURCE))
sys.path.insert(0, os.path.abspath("../../laytracer"))

from _ext.changelog import generate_changelog_include  # noqa: E402

generate_changelog_include(PROJECT_ROOT, DOCS_SOURCE)

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.coverage",
    "sphinx.ext.mathjax",
    "sphinx.ext.doctest",
    "sphinx.ext.viewcode",
    "sphinx.ext.extlinks",
    "sphinx.ext.intersphinx",
    "sphinx_design",    
    "sphinxcontrib.bibtex",
    "_ext.bibliography",
    "matplotlib.sphinxext.plot_directive",
    "numpydoc",
    "sphinx_gallery.gen_gallery",
]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "pandas": ("https://pandas.pydata.org/pandas-docs/stable/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
    "plotly": ('https://plotly.com/python-api-reference/', None),    
}

# Generate autodoc stubs with summaries from code
autosummary_generate = True

# Include Python objects as they appear in source files
autodoc_member_order = "bysource"

# Default flags used by autodoc directives
autodoc_default_flags = ["members"]

# Avoid showing typing annotations in doc
autodoc_typehints = "none"

numpydoc_show_class_members = False
numpydoc_show_inherited_class_members = False
numpydoc_class_members_toctree = False

# Gallery configuration
sphinx_gallery_conf = {
    # path to your examples scripts
    "examples_dirs": [
        "../../examples",        
    ],
    # path where to save gallery generated examples
    "gallery_dirs": ["examples"],
    #"tutorials"],
    "filename_pattern": r"\.py", #include all examples
    #"filename_pattern": r"02_amplitude_analysis.py", #include specific example only
    # Ignore pattern to exclude specific files (useful to exclude demanding examples)
    #"ignore_pattern": r"\03_*\.py$", #exclude by mask
    #"ignore_pattern": r"\.py$", # exclude all examples
    # Remove the "Download all examples" button from the top level gallery
    "download_all_examples": False,
    # Sort gallery examples by file name instead of number of lines (default)
    "within_subsection_order": ExampleTitleSortKey,
    # directory where function granular galleries are stored
    "backreferences_dir": "api/generated/backreferences",
    # Modules for which function level galleries are created.
    "doc_module": "laytracer",
    # Insert links to documentation of objects in the examples
    "reference_url": {"laytracer": None},
    # Add scraper for plotly
    # 'image_scrapers': ('matplotlib',plotly_sg_scraper),    
}

# Always show the source code that generates a plot
plot_include_source = True
plot_formats = ["png"]

# Sphinx project configuration
templates_path = ["_templates"]
exclude_patterns = ["_build", "**.ipynb_checkpoints", "**.ipynb", "**.md5"]
source_suffix = ".rst"

# The encoding of source files.
source_encoding = "utf-8-sig"
master_doc = "index"

# Version
try:
    release = pkg_version("laytracer")
except PackageNotFoundError:
    release = "dev"

version = release.split("+")[0]

if version == "unknown":
    version = "dev"

# General
author = "Denis Anikiev"
year = datetime.date.today().year
project = "LayTracer"
project_summary = "Fast two-point seismic ray tracing in layered media"
copyright = f"{year}, {author}"


# These enable substitutions using |variable| in the rst files
rst_epilog = """
.. |year| replace:: {year}
""".format(
    year=year
)
html_static_path = ["_static"]
html_last_updated_fmt = "%b %d, %Y"
html_title = "LayTracer"
html_short_title = "LayTracer"
html_logo = "_static/laytracer-logo-medium.svg"
html_favicon = "_static/laytracer-icon-circle.svg"
html_extra_path = []
pygments_style = "default"
add_function_parentheses = False
html_show_sourcelink = False
html_show_sphinx = True
html_show_copyright = True

# Check if on GitHub CI
on_github_ci = os.environ.get("GITHUB_ACTIONS") == "true"
github_repository = os.environ.get("GITHUB_REPOSITORY", "")
github_repo_name = github_repository.split("/")[-1] if github_repository else ""

if on_github_ci:
    pdf_url = f"/{github_repo_name}/_static/laytracer.pdf" if github_repo_name else "/_static/laytracer.pdf"
else:
    pdf_url = "/_static/laytracer.pdf"

# Theme config
html_theme = "pydata_sphinx_theme"
html_theme_options = {
    "logo": {
        "image_light": "laytracer-logo-medium.svg",
        "image_dark": "laytracer-logo-medium.svg",
    },
    "icon_links": [        
        {         
            "name": "GitHub",         
            "url": "https://github.com/danikiev/LayTracer",
            "icon": "fab fa-github",            
            "type": "fontawesome",
        },
        {            
            "name": "Download as PDF",
            "url": pdf_url,            
            "icon": "fas fa-file-pdf",
            "type": "fontawesome",
        }        
    ],
    "footer_start": ["copyright"],
    "footer_center": ["sphinx-version"],
    "show_nav_level": 3,
    "navigation_depth": 3,
    "collapse_navigation": True,
}

# Custom CSS
html_css_files = [
    'css/custom.css',    
]

# Custom sidebar settings for specific pages
html_sidebars = {    
    'overview': [],        # Hide sidebar on the overview page
    'getting_started': [], # Hide sidebar on the getting_started page
    'methodology': [],     # Hide sidebar on the methodology page
    'contributing': [],    # Hide sidebar on the contributing page
    'changelog': [],       # Hide sidebar on the changelog page
    'citing': [],          # Hide sidebar on the citing page
    'credits': []          # Hide sidebar on the credits page
}

html_context = {
    "menu_links_name": "Repository",    
    # Custom variables to enable "Improve this page"" and "Download notebook"
    # links
    "doc_path": "docs/source",
    "galleries": sphinx_gallery_conf["gallery_dirs"],
    "gallery_dir": dict(
        zip(sphinx_gallery_conf["gallery_dirs"], sphinx_gallery_conf["examples_dirs"])
    ),
    "github_project": "LayTracer",
    "github_repo": "LayTracer",
    "github_version": "main",
}

# Load the custom CSS files (needs sphinx >= 1.6 for this to work)
def setup(app):
    app.add_css_file("style.css")

# bibtex
bibtex_bibfiles = ["references.bib"]
#bibtex_default_style = "unsrt"
bibtex_reference_style = "author_year"
# ``sphinx_gallery_conf`` intentionally contains ``ExampleTitleSortKey``.  It
# cannot be pickled by Sphinx's environment cache, but this does not affect the
# rendered documentation or gallery ordering.
suppress_warnings = [
    "bibtex.duplicate_label",
    "bibtex.duplicate_citation",
    "design.fa-build",
    "config.cache",
]

# Latex Setup for conversion to PDF
latex_logo = "_static/laytracer-logo-full.pdf"

latex_elements = {
    'releasename': 'version',
    # The PDF is read on screen, so a chapter starts on the next page instead of the
    # next right-hand one, which could leave a blank page before it
    'extraclassoptions': 'openany',
    'preamble': r'''
\usepackage{csquotes}
\usepackage[titles]{tocloft}
% The reference list at the end of the PDF has the title of the reference lists of the HTML pages
\addto\captionsenglish{\renewcommand{\bibname}{References}}
\usepackage{qrcode}
\AtEndDocument{%
\clearpage
\thispagestyle{empty}
\begin{center}
{\Large Online documentation}\par
\vspace{0.8cm}
\qrcode[height=5cm]{https://danikiev.github.io/LayTracer/}\par
\vspace{0.6cm}
\href{https://danikiev.github.io/LayTracer/}{danikiev.github.io/LayTracer}
\end{center}
}
    ''',
    'maketitle': rf'''
\begin{{titlepage}}
\centering
\vspace*{{2.2cm}}
\begin{{center}}
\sphinxincludegraphics[width=\textwidth]{{laytracer-logo-full.pdf}}\par
\end{{center}}
%\vspace{{1.2cm}}
%{{\Huge {project} \par}}
\vspace{{1.2cm}}
%{{\Large {project_summary} \par}}
\vfill
{{\Large {author} \par}}
\vspace{{0.3cm}}
{{\large Version {release} \par}}
\vspace{{0.8cm}}
{{\large \today \par}}
\end{{titlepage}}
\clearpage
''',
}

# Use more advanced LaTeX to deal with unicode characters
#latex_engine = 'xelatex'
latex_engine = 'lualatex'
latex_use_xindy = False

# Add fontawesome icons in PDF 
#sd_fontawesome_latex = True # Causes conflict with already loaded fontawesome package
