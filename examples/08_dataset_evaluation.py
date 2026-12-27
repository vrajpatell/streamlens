"""Evaluate models on a fixed random sample of a labelled Hugging Face dataset.

    pip install "streamlens-ml[huggingface]"
    python examples/08_dataset_evaluation.py --dataset ylecun/mnist --revision main

Without ``--dataset`` it builds a small labelled dataset in memory, so it runs offline.
"""

import argparse

import streamlens as sl
from streamlens.demo import classify_shapes, classify_shapes_fixed
from streamlens.integrations.datasets import DatasetSource


def shapes_dataset(count: int = 120):
    """Synthetic shapes, half of them in low light."""
    import datasets
    from PIL import Image

    images, labels = [], []
    for item in sl.SyntheticFrames(count, dim_from=count // 2).items():
        images.append(Image.fromarray(item.value))
        labels.append(item.label)
    return datasets.Dataset.from_dict({"image": images, "label": labels})


def evaluate(dataset=None, sample: int = 60, **options) -> sl.ComparisonReport:
    source = DatasetSource(dataset or shapes_dataset(), sample=sample, seed=7, **options)
    report = sl.compare(
        {"adaptive": classify_shapes, "fixed": classify_shapes_fixed},
        dataset=source,
        output="predictions",
    )
    report.show()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset")
    parser.add_argument("--split", default="test")
    parser.add_argument("--revision", help="commit hash or branch")
    args = parser.parse_args()
    if args.dataset:
        evaluate(args.dataset, split=args.split, revision=args.revision)
    else:
        evaluate()
