import argparse
import json
import logging
import threading
import time

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd

from classifier.criteria_classifier import CriteriaClassifier
from classifier.dialog_decomposer import DialogDecomposer
from classifier.llm import GigaChatClient
from classifier.schemas import InputData


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


INPUT_COLUMN = "INPUT:input"
GOLDEN_COLUMN = "GOLDEN:agent"
FILENAME_COLUMN = "FILENAME"

DEFAULT_INPUT = (
    "/home/work/22850885@sigma.sbrf.ru/project/workplaces/"
    "data/tagme_balanced_small_dataset.csv"
)

_thread_local = threading.local()


# --------------------------------------------------
# THREAD-LOCAL CLIENTS
# --------------------------------------------------

def get_pipeline() -> tuple[DialogDecomposer, CriteriaClassifier]:
    """Создаёт отдельный экземпляр клиента для каждого потока."""

    if not hasattr(_thread_local, "pipeline"):
        client = GigaChatClient(
            provider="sigma",
            model="DeepSeek-V4.1-Flash",
        )

        _thread_local.pipeline = (
            DialogDecomposer(client=client),
            CriteriaClassifier(client=client),
        )

    return _thread_local.pipeline


# --------------------------------------------------
# INPUT
# --------------------------------------------------

def load_criteria(path: Path) -> list[dict[str, Any]]:
    """Загружает список подкритериев из JSON."""

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, list):
        classes = data
    elif isinstance(data, dict):
        classes = data.get("classes")

        if classes is None and isinstance(data.get("premarkup"), dict):
            classes = data["premarkup"].get("classes")
    else:
        raise ValueError(
            "Файл подкритериев должен содержать JSON-массив "
            "или объект с полем classes."
        )

    if not isinstance(classes, list):
        raise ValueError("В файле не найден корректный массив подкритериев.")

    if not classes:
        raise ValueError("Список подкритериев пуст.")

    # Проверяем структуру и уникальность названий.
    names = []

    for index, criterion in enumerate(classes):
        if not isinstance(criterion, dict):
            raise ValueError(
                f"Подкритерий с индексом {index} должен быть объектом."
            )

        name = criterion.get("name")

        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                f"У подкритерия с индексом {index} отсутствует поле name."
            )

        names.append(name)

    if len(names) != len(set(names)):
        raise ValueError("В списке подкритериев есть повторяющиеся названия.")

    logger.info("Загружено подкритериев: %d", len(classes))

    return classes


def parse_input(value: Any) -> InputData:
    """Преобразует значение INPUT:input в InputData."""

    if isinstance(value, str):
        value = json.loads(value)

    if not isinstance(value, dict):
        raise ValueError("INPUT:input должен содержать JSON-объект.")

    return InputData.model_validate(value)


# --------------------------------------------------
# RETRIES
# --------------------------------------------------

def execute_with_retries(
    function,
    retries: int,
    retry_delay: float,
    stage: str,
):
    """Повторяет выполнение этапа при возникновении ошибки."""

    for attempt in range(retries + 1):
        try:
            return function()

        except Exception:
            if attempt >= retries:
                raise

            logger.warning(
                "%s: ошибка на попытке %d/%d. Повтор через %.1f сек.",
                stage,
                attempt + 1,
                retries + 1,
                retry_delay,
                exc_info=True,
            )

            time.sleep(retry_delay)


# --------------------------------------------------
# PROCESSING
# --------------------------------------------------

def process_row(
    row_index: int,
    row: dict[str, Any],
    criteria: list[dict[str, Any]],
    retries: int,
    retry_delay: float,
) -> dict[str, Any]:
    """Обрабатывает одну строку датасета."""

    result = {
        "row_index": row_index,
        "filename": row.get(FILENAME_COLUMN, ""),
        "golden": row.get(GOLDEN_COLUMN, ""),
        "session_id": "",
        "decomposition": "",
        "classification": "",
        "status": "failed",
        "failed_stage": "",
        "error": "",
    }

    try:
        input_data = parse_input(row[INPUT_COLUMN])

    except Exception as error:
        result["failed_stage"] = "input"
        result["error"] = repr(error)
        return result

    decomposer, classifier = get_pipeline()

    # --------------------------------------------------
    # NODE 1: DIALOG DECOMPOSITION
    # --------------------------------------------------

    try:
        decomposition = execute_with_retries(
            function=lambda: decomposer.decompose(input_data),
            retries=retries,
            retry_delay=retry_delay,
            stage=f"row={row_index} decomposition",
        )

        result["session_id"] = decomposition.dialog.session_id

        result["decomposition"] = json.dumps(
            decomposition.model_dump(mode="json"),
            ensure_ascii=False,
        )

    except Exception as error:
        result["failed_stage"] = "decomposition"
        result["error"] = repr(error)
        return result

    # --------------------------------------------------
    # NODE 2: CRITERIA CLASSIFICATION
    # --------------------------------------------------

    try:
        classification = execute_with_retries(
            function=lambda: classifier.classify(
                dialog=decomposition.dialog,
                premarkup_classes=criteria,
            ),
            retries=retries,
            retry_delay=retry_delay,
            stage=f"row={row_index} classification",
        )

        result["classification"] = json.dumps(
            [
                item.model_dump(mode="json")
                for item in classification
            ],
            ensure_ascii=False,
        )

    except Exception as error:
        result["failed_stage"] = "classification"
        result["error"] = repr(error)
        return result

    result["status"] = "completed"

    return result


# --------------------------------------------------
# OUTPUT
# --------------------------------------------------

def save_results(
    results: dict[int, dict[str, Any]],
    output_path: Path,
) -> None:
    """Сохраняет результаты в исходном порядке строк."""

    ordered_results = [
        results[index]
        for index in sorted(results)
    ]

    dataframe = pd.DataFrame(ordered_results)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    dataframe.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )


def save_metrics(
    results: dict[int, dict[str, Any]],
    metrics_path: Path,
    total: int,
) -> None:
    """Сохраняет агрегированную статистику обработки."""

    values = list(results.values())

    completed = sum(
        item["status"] == "completed"
        for item in values
    )

    failed = sum(
        item["status"] == "failed"
        for item in values
    )

    metrics = {
        "total": total,
        "processed": len(values),
        "completed": completed,
        "failed": failed,
        "failed_by_stage": {
            stage: sum(
                item["failed_stage"] == stage
                for item in values
            )
            for stage in (
                "input",
                "decomposition",
                "classification",
            )
        },
        "completion_rate": round(
            completed / total,
            4,
        ) if total else 0,
    }

    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(
            metrics,
            file,
            ensure_ascii=False,
            indent=2,
        )

    logger.info("Метрики: %s", metrics)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Декомпозиция и классификация банковских диалогов."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path(DEFAULT_INPUT),
        help="Путь к исходному CSV.",
    )

    parser.add_argument(
        "--criteria-file",
        type=Path,
        required=True,
        help="Путь к JSON-файлу с подкритериями.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/evaluation_results.csv"),
        help="Путь к CSV с результатами.",
    )

    parser.add_argument(
        "--workers",
        "-w",
        type=int,
        default=1,
        help="Количество параллельных потоков.",
    )

    parser.add_argument(
        "--retries",
        type=int,
        default=2,
        help="Количество повторных попыток для каждой ноды.",
    )

    parser.add_argument(
        "--retry-delay",
        type=float,
        default=2.0,
        help="Задержка между повторными попытками в секундах.",
    )

    parser.add_argument(
        "--save-every",
        type=int,
        default=10,
        help="Сохранять результаты после каждых N обработанных строк.",
    )

    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers должен быть не меньше 1.")

    if args.retries < 0:
        parser.error("--retries не может быть отрицательным.")

    if args.retry_delay < 0:
        parser.error("--retry-delay не может быть отрицательным.")

    if args.save_every < 1:
        parser.error("--save-every должен быть не меньше 1.")

    # --------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------

    logger.info("Загрузка датасета: %s", args.input)

    dataframe = pd.read_csv(
        args.input,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
    )

    required_columns = {
        INPUT_COLUMN,
        GOLDEN_COLUMN,
    }

    missing_columns = required_columns - set(dataframe.columns)

    if missing_columns:
        raise ValueError(
            f"В CSV отсутствуют обязательные колонки: {missing_columns}"
        )

    criteria = load_criteria(args.criteria_file)

    total = len(dataframe)

    if total == 0:
        raise ValueError("Исходный датасет пуст.")

    logger.info("Строк в датасете: %d", total)
    logger.info("Количество потоков: %d", args.workers)

    rows = dataframe.to_dict(orient="records")

    results: dict[int, dict[str, Any]] = {}

    metrics_path = args.output.with_name(
        f"{args.output.stem}_metrics.json"
    )

    # --------------------------------------------------
    # PARALLEL PROCESSING
    # --------------------------------------------------

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                process_row,
                row_index,
                row,
                criteria,
                args.retries,
                args.retry_delay,
            ): row_index
            for row_index, row in enumerate(rows)
        }

        for completed_count, future in enumerate(
            as_completed(futures),
            start=1,
        ):
            row_index = futures[future]

            try:
                result = future.result()

            except Exception as error:
                result = {
                    "row_index": row_index,
                    "filename": rows[row_index].get(FILENAME_COLUMN, ""),
                    "golden": rows[row_index].get(GOLDEN_COLUMN, ""),
                    "session_id": "",
                    "decomposition": "",
                    "classification": "",
                    "status": "failed",
                    "failed_stage": "pipeline",
                    "error": repr(error),
                }

            results[row_index] = result

            logger.info(
                "[%d/%d] row=%d | status=%s | stage=%s",
                completed_count,
                total,
                row_index,
                result["status"],
                result["failed_stage"] or "-",
            )

            if completed_count % args.save_every == 0:
                save_results(results, args.output)

                save_metrics(
                    results=results,
                    metrics_path=metrics_path,
                    total=total,
                )

    # --------------------------------------------------
    # FINAL SAVE
    # --------------------------------------------------

    save_results(results, args.output)

    save_metrics(
        results=results,
        metrics_path=metrics_path,
        total=total,
    )

    logger.info("Обработка завершена.")
    logger.info("Результаты: %s", args.output)
    logger.info("Метрики: %s", metrics_path)


if __name__ == "__main__":
    main()



# python evaluate.py \
#     --input /path/to/dataset.csv \
#     --criteria-file data/criteria.json \
#     --output data/evaluation_results.csv \
#     --workers 5 \
#     --retries 2 \
#     --save-every 10