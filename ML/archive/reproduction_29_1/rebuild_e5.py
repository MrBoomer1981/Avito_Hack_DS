"""Rebuild the saved ranker predictions with a local copy of the pinned E5 weights."""
from argparse import ArgumentParser
import importlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from reproduce import E5_ARCHIVE, ROOT, extract

WEIGHTS = ROOT / "e5_small_fd1525a"


def rebuild(output):
    if not (WEIGHTS / "model.safetensors").is_file():
        raise FileNotFoundError(f"Разместите веса в {WEIGHTS}")
    if output.exists():
        raise FileExistsError(f"Выберите новый каталог: {output}")

    with TemporaryDirectory(prefix="avito-e5-handoff-") as temp:
        work = Path(temp)
        code = work / "source"
        extract(E5_ARCHIVE, code, ("train_rankers.py", "extra_features.py",
                                   "results/paired_predictions.csv", "results/catalogue_scores.csv"))
        sys.path.insert(0, str(code))
        ranker = importlib.import_module("train_rankers")
        options = SimpleNamespace(root=ROOT, output=output, reference_dir=None, e5_model=WEIGHTS, threads=4)
        with threadpool_limits(limits=4):
            ranker.run(options, work / "fit")

        for name, keys in [("catalogue_scores.csv", ["listing_id"]),
                           ("paired_predictions.csv", ["protocol", "seed", "fold", "listing_id"])]:
            old = pd.read_csv(code / "results" / name).set_index(keys).sort_index()
            new = pd.read_csv(output / name).set_index(keys).sort_index()
            if not old.index.equals(new.index):
                raise ValueError(f"Наборы строк отличаются в {name}")
            fields = ["e5_prob", "text_prob", "chronology_prob", "both_prob"]
            delta = (new[fields] - old[fields]).abs()
            if not np.isfinite(delta.to_numpy()).all():
                raise ValueError(f"Некорректная оценка в {name}")
            print(f"{name}. Максимальное отклонение вероятностей")
            print(delta.max().to_string())


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "retrained_e5")
    rebuild(parser.parse_args().output.resolve())
