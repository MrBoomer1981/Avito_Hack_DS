"""Build the 29.1 submission from archived E5 probabilities and project inputs."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
from shutil import copy2, copytree
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
CANDIDATES = Path("submission_challenger_e5")
CONTACT = CANDIDATES / "contact_repairs"
ADAPTIVE = CANDIDATES / "same_contact_adaptive"
DIALOGUE_CSV = CANDIDATES / "submission_e5_dialogue_f1.csv"
CONTACT_CSV = CONTACT / "submission_contact_repair.csv"
CONFIRMED_CSV = ADAPTIVE / "submission_same_contact_adaptive.csv"
E5_ARCHIVE = CANDIDATES / "avito_dialogue_f1_experiment.zip"
CONTACT_ARCHIVE = CONTACT / "avito_contact_repair_audit.zip"
ADAPTIVE_ARCHIVE = ADAPTIVE / "avito_same_contact_experiments.zip"
PARQUET = Path("Avito_Hack_DS/DS/Shubin's_workspace/cleaned_data/parquet")
CHAT_RESEARCH = Path("Исследование_переписок")
EXPECTED_SHA256 = "a7185c056d7165ba2392704172770fd61e2564d84e751a44f8b7f5fe06fdad18"


def extract(source, target, names):
    with ZipFile(ROOT / source) as archive:
        for name in names:
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(name))


def run(step, file, work, *args):
    print(f"\n{step}", flush=True)
    subprocess.run([sys.executable, str(file), *map(str, args)], cwd=work, check=True)


def verify_csv(path, inputs):
    with (inputs / "data/listings.csv").open(encoding="utf-8-sig", newline="") as source:
        ids = {row["listing_id"] for row in csv.DictReader(source)}
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != ["listing_id", "is_deal"]:
            raise ValueError("Недопустимый заголовок submission.csv")
        predictions = list(reader)
    predicted_ids = {row["listing_id"] for row in predictions}
    if len(predictions) != 15274 or len(predicted_ids) != len(predictions) or predicted_ids != ids:
        raise ValueError("Не совпали число или набор объявлений")
    if any(row["is_deal"] not in {"0", "1"} for row in predictions):
        raise ValueError("Недопустимое значение is_deal")
    actual_hash = sha256(path.read_bytes()).hexdigest()
    if actual_hash != EXPECTED_SHA256:
        raise ValueError(f"CSV отличается от версии на 29,1. SHA-256 нового файла: {actual_hash}")
    return actual_hash


def reproduce(output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Выберите новый путь для результата: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix="avito-handoff-") as directory:
        work = Path(directory)
        for name in ("data", PARQUET, CHAT_RESEARCH):
            copytree(ROOT / name, work / name)
        for name in (Path("challenger_submission.csv"), Path("hybrid.zip"), E5_ARCHIVE,
                     CANDIDATES / "ranker_catalogue_probabilities.csv"):
            target = work / name
            target.parent.mkdir(parents=True, exist_ok=True)
            copy2(ROOT / name, target)

        e5 = work / "stage_dialogue"
        extract(E5_ARCHIVE, e5, ("export_candidate.py", "compare.py",
                                 "results/paired_predictions.csv", "results/catalogue_scores.csv"))
        run("Ранжирование и квоты E5", e5 / "export_candidate.py", work)
        if (work / DIALOGUE_CSV).read_bytes() != (ROOT / DIALOGUE_CSV).read_bytes():
            raise ValueError("Ряд прогнозов диалоговой модели отличается от архива")

        contact = work / "stage_contact"
        extract(CONTACT_ARCHIVE, contact, ("audit.py", "specialists.py", "evaluate_repairs.py",
                                           "export_repairs.py", "export_candidate.py", "compare.py"))
        run("Разметка контрольных срезов", contact / "audit.py", work)
        run("Обучение эксперта для объявлений без опроса", contact / "specialists.py", work)
        run("Контактные поправки", contact / "export_repairs.py", work)
        if (work / CONTACT_CSV).read_bytes() != (ROOT / CONTACT_CSV).read_bytes():
            raise ValueError("Ряд прогнозов contact_repair отличается от архива")

        adaptive = work / "stage_adaptive"
        extract(ADAPTIVE_ARCHIVE, adaptive, ("code/same_contact.py", "code/sequences.py",
                 "code/contact_journey.py", "code/evaluate_repairs.py", "code/specialists.py",
                 "inputs/evaluation_inputs.csv"))
        rebuilt = adaptive / "submission.csv"
        run("Адаптивная поправка за совпадение покупателя", adaptive / "code/same_contact.py", work,
            "--output", adaptive / "results", "--export", rebuilt)
        result_hash = verify_csv(rebuilt, ROOT)
        if rebuilt.read_bytes() != (ROOT / CONFIRMED_CSV).read_bytes():
            raise ValueError("Итог побайтово отличается от отправленного CSV")
        with output.open("xb") as result:
            result.write(rebuilt.read_bytes())

    print(f"Проверено 15 274 уникальных объявления. SHA-256 {result_hash}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced" / "submission.csv")
    args = parser.parse_args()
    print(reproduce(args.output))


if __name__ == "__main__":
    main()
