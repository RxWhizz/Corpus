# MCP server

`corpus-mcp` gives an AI assistant the tools to measure images on your computer, through the
[Model Context Protocol](https://modelcontextprotocol.io). It needs Python 3.11 or later.

## Install

Install the Python package from PyPI in its own environment:

```bash
python -m venv corpus-env
corpus-env/bin/python -m pip install "corpus-tem[mcp]"
corpus-env/bin/corpus-mcp --allow-dir /path/to/micrographs --check
```

On Windows the programs are in `corpus-env\Scripts`. The last command shows the folders that the
server would use. The package does not include the Electron desktop app. For the `ai` and `hybrid` methods,
install `corpus-tem[ai,mcp]`. AI is optional and uses AGPL-3.0 components and separately
downloaded weights.

## Connect a client

The server runs on your computer and talks over stdio, so it needs a client that also runs there.
Replace the paths with yours, and use absolute ones.

**Claude Code**

```bash
claude mcp add corpus -- /path/to/corpus-env/bin/corpus-mcp --allow-dir /path/to/micrographs
```

Add `--scope project` before `corpus` to share it with a project through `.mcp.json`.

**Claude Desktop**: *Settings > Developer > Edit Config*, then quit and open the application again.

```json
{
  "mcpServers": {
    "corpus": {
      "command": "/path/to/corpus-env/bin/corpus-mcp",
      "args": ["--allow-dir", "/path/to/micrographs"]
    }
  }
}
```

**Gemini CLI**: the same `mcpServers` block in `~/.gemini/settings.json`, or in
`.gemini/settings.json` inside a project. Its default time limit is 10 minutes per call; raise
`timeout` (milliseconds) for large batches.

**Other clients**: any client that starts local stdio servers needs the same command and arguments.
There are files to copy in
[Examples/agent_integration/mcp_clients](../Examples/agent_integration/mcp_clients).

**Web assistants** such as ChatGPT or claude.ai in the browser connect to remote servers over
HTTPS. They cannot start this server or read your files. Corpus does not offer a remote server yet.
An assistant with its own terminal can use the [`corpus` command](cli.md) on the images uploaded to it.

In December 2026 the server was used as shown from Claude Code and from Claude Desktop, the latter on
Linux only. Claude Desktop on Windows and macOS, and the other clients, follow their public
documentation and were not tried. The server itself is tested with the official MCP client over stdio.

## Tools

| Tool | Does | Writes files |
|---|---|---|
| `get_capabilities` | Methods, formats, readable folders, counting rules, limitations, citation | |
| `inspect_image` | Size, format, grey levels and possible problems | |
| `detect_scale_bar` | Proposes the scale bar in pixels. Never the nanometres | |
| `analyze_image` | Segments and measures one image; returns a summary and the annotated image | Yes |
| `analyze_batch` | The same for several images, with a calibration for each one | Yes |
| `count_particles` | Counts under explicit criteria | |
| `get_statistics` | Statistics by run, image or sample | |
| `get_results` | Summary, files and measurements, by pages | |
| `export_results` | Masks, COCO, figures, tables or ZIP of a finished analysis | Yes |
| `validate_measurements` | Compares with reference measurements | Yes |
| `list_models` | Official models, licence and state | |
| `download_model` | Downloads a model after accepting its licence. **The only one that uses the network** | Yes |

The tools after an analysis take its `run_id` and measure nothing again. Unknown parameters are
errors, so a misspelt limit is not ignored. Files are listed with their path and a resource address
such as `corpus://runs/<run_id>/measurements.csv`. Long lists are cut and give their total.

Errors have a `code`, a `message` and usually a `hint`:

| Code | What to do |
|---|---|
| `calibration_required` | Ask the user for the scale, or offer pixel units |
| `calibration_error` | The scale is not valid, or no bar was found |
| `invalid_parameter` | Correct the parameter |
| `access_denied` | The file is outside the allowed folders |
| `model_unavailable` | Offer the classical method, or ask to download the model |
| `limit_exceeded` | Split the batch or reduce the image |
| `image_unreadable`, `run_unavailable`, `export_failed`, `invalid_reference` | See the message |

## Security and privacy

- **Folders.** The server only reads inside `--allow-dir` (or `CORPUS_ALLOWED_DIRS`). Without them
  it uses the folder where it starts, unless that is your home folder or a whole disk. Links are
  followed before checking, so a link cannot lead outside.
- **Writing.** Only in new folders inside `--output-dir` (by default `corpus_results` in the first
  allowed folder). It never overwrites or deletes a run.
- **Network.** Images are not sent anywhere by Corpus. The assistant does receive the results and a
  reduced copy of the annotated image, which go to its provider like the rest of the conversation.
  With `include_preview=false` only text is returned. If the images cannot leave your computer, use
  the desktop application or a local model.
- **Models.** Only registered models, verified by checksum. The server refuses other `.pt` files,
  because loading one can run code. `CORPUS_OFFLINE=1` turns downloads off.
- **Commands.** No tool runs commands or scripts.
- **Limits.** 200 MB and 100 megapixels per image, 200 images per batch, 2 analyses at a time and
  30 minutes per call. `corpus-mcp --help` shows how to change them.

A batch stops after the current image when the call is cancelled or runs out of time, and the
finished images are kept.

## If it does not work

- `corpus-mcp --allow-dir FOLDER --check` shows whether it is installed and which folders it uses.
- "The server has no folder it may read": add `--allow-dir` to the client configuration.
- Logs go to stderr, which clients save in their own logs. stdout is only for the protocol.
