# Examples for AI assistants

| File | Contents |
|---|---|
| `demo_manifest.csv` | The six demo images, each with its calibration, sample and limits |
| `build_reference.py` | Writes their exact geometry as a reference table |
| `mcp_clients/claude_desktop_config.json` | Claude Desktop |
| `mcp_clients/claude_code.mcp.json` | Claude Code; copy it as `.mcp.json` in your project |
| `mcp_clients/gemini_settings.json` | Gemini CLI; add it to `~/.gemini/settings.json` |

From the root of the repository:

```bash
corpus batch --manifest Examples/agent_integration/demo_manifest.csv --output-dir corpus_results \
  --format csv,jpg,png,coco,figures,zip
```

Expected: 21 particles in 6 images, 11 that pass the automatic checks and 10 to review. The settings
are the ones of the [regression baseline](../demo_dataset/expected/README.md).
[The guide](../../docs/agent-integration.md#a-complete-analysis) explains the rest.
