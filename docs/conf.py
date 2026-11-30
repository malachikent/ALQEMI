# Sphinx configuration for ALQEMI's documentation.
# Options: https://www.sphinx-doc.org/en/master/usage/configuration.html
import os
import sys

# Import ALQEMI from the source tree, even if it is not installed.
sys.path.insert(0, os.path.abspath('..'))

import alqemi  # noqa: E402,F401

# -- Project information -----------------------------------------------------

project = 'ALQEMI'
copyright = ("2026, Malachi Kent. Project structure based on the "
             "Computational Molecular Science Python Cookiecutter version 1.11")
author = 'Malachi Kent'

# -- General configuration ---------------------------------------------------

extensions = [
    'sphinx.ext.autosummary',
    'sphinx.ext.autodoc',
    'sphinx.ext.mathjax',
    'sphinx.ext.viewcode',
    'sphinx.ext.napoleon',
    'sphinx_design',
    'sphinx_copybutton',
]

autosummary_generate = True
napoleon_google_docstring = False
napoleon_use_param = False
napoleon_use_ivar = True

source_suffix = '.rst'
master_doc = 'index'
language = 'en'
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']
pygments_style = 'default'

# -- HTML output -------------------------------------------------------------

html_theme = 'pydata_sphinx_theme'
