# Contributing to Corpus

Thank you for your interest in Corpus. Bug reports, questions, comparisons with your
own measurements, documentation fixes and code are all welcome, in English or Spanish.
Everyone taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Ways to help

- **Report a problem or suggest an improvement** in
  [Issues](https://github.com/RxWhizz/Corpus/issues). Search first in case it is
  already there.
- **Tell us how it measures your samples.** Agreement with expert measurements on real
  images is not established yet, so an independent comparison is one of the most useful
  contributions. The [validation guide](docs/validation/README.md) explains how to make one.
- **Improve the code or the documentation** with a pull request.

For a large change, please open an issue first so we can agree on the approach.

## Set up a development copy

Follow the [installation steps](README.md#installation), then add the development tools
with the Python of `.venv`:

```bash
python -m pip install -r requirements-dev.txt
```

## Before you open a pull request

Work on a branch created from `main` and run the checks that CI also runs:

```bash
ruff check .                  # lint
pytest tests -q               # unit tests
python -m corpus.dev.smoke    # end-to-end check without the interface
```

If you changed the interface, also run `npm run check:node` and `npm run qa:gui`.

Please keep in mind:

- **One topic per pull request**, with a short explanation of why it is needed.
- **Add a test** when you fix a bug or change behaviour.
- **Changes in measured values must be deliberate.** If a change alters the results of
  the demo images, say so and explain why the new values are better.
- **Measurement logic belongs in `corpus/`**, where it can be tested without the
  interface. `measurement_modes.py`, `corpus/cli.py` and `corpus/mcp/` only translate arguments
  and answers.
- **AI segmentation stays optional.** Corpus must install, run and pass its tests
  without a trained model.
- Add a line to [CHANGELOG.md](CHANGELOG.md) if users will notice the change.

## Images and data

Only share images that you made or that you have permission to publish. For images from
articles, include the DOI and the licence, and check the figure caption: reviews often
reproduce figures from other publishers that the article's licence does not cover. See
[Dataset sources](docs/dataset_sources.md).

Please do not attach unpublished images from other people to an issue. A small synthetic
image that shows the same problem is often enough.

## How decisions are made

Corpus is maintained by one person, [@RxWhizz](https://github.com/RxWhizz), who reviews
contributions and makes the final decision, explaining it in the issue or pull request.
Contributions are credited through the commit history and are released under the
[MIT License](LICENSE).
