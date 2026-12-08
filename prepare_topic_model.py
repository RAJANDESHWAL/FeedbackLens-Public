"""Download only the pinned MiniLM files for offline topic analysis."""

import argparse
from pathlib import Path

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
FILES = (
    "1_Pooling/config.json",
    "config.json",
    "config_sentence_transformers.json",
    "model.safetensors",
    "modules.json",
    "sentence_bert_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
)


def main():
    from huggingface_hub import snapshot_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/pretrained/topic-minilm"))
    args = parser.parse_args()
    print(snapshot_download(MODEL_ID, revision=REVISION, local_dir=args.out, allow_patterns=FILES))


if __name__ == "__main__":
    main()
