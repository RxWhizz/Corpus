"""MCP server: Corpus as a set of tools for AI assistants.

- :mod:`corpus.mcp.service`: what each tool does, on top of :mod:`corpus.api`, and the
  limits on folders and resources. Needs no MCP package.
- :mod:`corpus.mcp.tools`: names, descriptions and typed parameters of the tools.
- :mod:`corpus.mcp.server`: command line and transport.

Install the optional dependency with ``pip install "corpus-tem[mcp]"`` (Python 3.11+).
"""
