"""Execute the sentiment notebook in a fresh kernel from this environment."""

from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat import NotebookNode


class ConsoleNotebook(NotebookClient):
    def process_message(self, msg, cell, cell_index) -> NotebookNode | None:
        if msg["header"]["msg_type"] == "stream":
            print(msg["content"]["text"], end="", flush=True)
        return super().process_message(msg, cell, cell_index)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    folder = root / "artifacts" / "sentiment"
    folder.mkdir(parents=True, exist_ok=True)
    notebook = nbformat.read(root / "notebooks" / "01_sentiment.ipynb", as_version=4)
    executed = ConsoleNotebook(
        notebook, timeout=3600, resources={"metadata": {"path": str(root)}}
    ).execute()
    nbformat.write(executed, folder / "01_sentiment.executed.ipynb")


if __name__ == "__main__":
    main()
