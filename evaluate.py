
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
from classifier.llm import GigaChatClient
from classifier.schemas import DecompositionResult


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(threadName)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ============================================================
# CONFIGURATION
# ============================================================

DEFAULT_DECOMPOSED = Path(
    "decomp_dialog/pool_1_decomposed.json"
)

DEFAULT_PREPARED = Path(
    "predicts/pool_1_prepared.json"
)

DEFAULT_OUTPUT = Path(
    "data/classification_results.csv"
)

_thread_local = threading.local()


# ============================================================
# THREAD-LOCAL CLASSIFIER
# ============================================================

def get_classifier() -> CriteriaClassifier:
    """Создаёт отдельный клиент и классификатор для каждого потока."""

    if not hasattr(_thread_local, "classifier"):
        client = GigaChatClient(
            provider="sigma",
            model="DeepSeek-V4.1-Flash",
        )

        _thread_local.classifier = CriteriaClassifier(
            client=client,
        )

    return _thread_local.classifier


# ============================================================
# JSON INPUT
# ============================================================

def load_json_array(path: Path) -> list[dict[str, Any]]:
    """Загружает JSON-массив объектов."""

    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")

    logger.info("Загрузка файла: %s", path)

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError(
            f"Файл {path} должен содержать JSON-массив."
        )

    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(
                f"Элемент с индексом {index} в {path} "
                "должен быть JSON-объектом."
            )

    logger.info("Загружено записей: %d", len(data))

    return data


def build_id_index(
    records: list[dict[str, Any]],
    source_name: str,
) -> dict[str, dict[str, Any]]:
    """Создаёт индекс записей по id и проверяет дубликаты."""

    indexed = {}

    for index, item in enumerate(records):
        record_id = item.get("id")

        if not isinstance(record_id, str) or not record_id.strip():
            raise ValueError(
                f"{source_name}: у записи с индексом {index} "
                "отсутствует корректный id."
            )

        if record_id in indexed:
            raise ValueError(
                f"{source_name}: обнаружен повторяющийся id: "
                f"{record_id}"
            )

        indexed[record_id] = item

    return indexed


# ============================================================
# PREPARED DATA
# ============================================================

def extract_prepared_data(
    item: dict[str, Any],
    record_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Извлекает допустимые критерии и эталонную разметку.

    part_system_prompt используется для получения premarkup.classes.
    result используется исключительно для последующей оценки.
    """

    part_system_prompt = item.get("part_system_prompt")

    if not isinstance(part_system_prompt, str):
        raise ValueError(
            f"id={record_id}: part_system_prompt должен быть строкой."
        )

    try:
        prompt_data = json.loads(part_system_prompt)

    except json.JSONDecodeError as error:
        raise ValueError(
            f"id={record_id}: не удалось разобрать part_system_prompt: "
            f"{error}"
        ) from error

    if not isinstance(prompt_data, dict):
        raise ValueError(
            f"id={record_id}: part_system_prompt "
            "должен содержать JSON-объект."
        )

    premarkup = prompt_data.get("premarkup")

    if not isinstance(premarkup, dict):
        raise ValueError(
            f"id={record_id}: в part_system_prompt "
            "отсутствует объект premarkup."
        )

    classes = premarkup.get("classes")

    if not isinstance(classes, list):
        raise ValueError(
            f"id={record_id}: premarkup.classes "
            "должен быть JSON-массивом."
        )

    if not classes:
        raise ValueError(
            f"id={record_id}: список premarkup.classes пуст."
        )

    result = item.get("result")

    if not isinstance(result, list):
        raise ValueError(
            f"id={record_id}: поле result должно быть JSON-массивом."
        )

    if not result:
        raise ValueError(
            f"id={record_id}: эталонный result пуст."
        )

    class_names = []
    golden_names = []

    for index, criterion in enumerate(classes):
        if not isinstance(criterion, dict):
            raise ValueError(
                f"id={record_id}: критерий с индексом {index} "
                "должен быть объектом."
            )

        name = criterion.get("name")

        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                f"id={record_id}: у критерия с индексом {index} "
                "отсутствует корректное поле name."
            )

        class_names.append(name)

    for index, criterion in enumerate(result):
        if not isinstance(criterion, dict):
            raise ValueError(
                f"id={record_id}: эталон с индексом {index} "
                "должен быть объектом."
            )

        name = criterion.get("name")

        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                f"id={record_id}: у эталона с индексом {index} "
                "отсутствует корректное поле name."
            )

        golden_names.append(name)

    if len(class_names) != len(set(class_names)):
        raise ValueError(
            f"id={record_id}: в premarkup.classes "
            "обнаружены повторяющиеся названия критериев."
        )

    if len(golden_names) != len(set(golden_names)):
        raise ValueError(
            f"id={record_id}: в result "
            "обнаружены повторяющиеся названия критериев."
        )

    if set(class_names) != set(golden_names):
        missing_in_golden = sorted(set(class_names) - set(golden_names))
        extra_in_golden = sorted(set(golden_names) - set(class_names))

        raise ValueError(
            f"id={record_id}: наборы критериев не совпадают. "
            f"Отсутствуют в result: {missing_in_golden}. "
            f"Лишние в result: {extra_in_golden}."
        )

    # Проверяем допустимые значения эталонной разметки.
    for criterion in result:
        answer = str(criterion.get("answer", ""))

        if answer not in ("0", "1"):
            raise ValueError(
                f"id={record_id}: некорректный golden answer "
                f"для критерия '{criterion['name']}': {answer!r}"
            )

    return classes, result


# ============================================================
# DECOMPOSED DIALOG
# ============================================================

def parse_decomposed_dialog(
    item: dict[str, Any],
    record_id: str,
) -> DecompositionResult:
    """Проверяет структуру готового декомпозированного диалога."""

    try:
        decomposition = DecompositionResult.model_validate(item)

    except Exception as error:
        raise ValueError(
            f"id={record_id}: некорректная структура "
            f"декомпозированного диалога: {error}"
        ) from error

    if decomposition.id != record_id:
        raise ValueError(
            f"id={record_id}: id внутри DecompositionResult "
            f"не совпадает с ключом записи: {decomposition.id}"
        )

    if not decomposition.dialog.messages:
        raise ValueError(
            f"id={record_id}: список dialog.messages пуст."
        )

    indexes = [
        message.index
        for message in decomposition.dialog.messages
    ]

    if len(indexes) != len(set(indexes)):
        raise ValueError(
            f"id={record_id}: обнаружены повторяющиеся "
            "индексы сообщений."
        )

    if indexes != sorted(indexes):
        raise ValueError(
            f"id={record_id}: сообщения расположены "
            "не в порядке index."
        )

    return decomposition


# ============================================================
# RETRIES
# ============================================================

def execute_with_retries(
    function,
    retries: int,
    retry_delay: float,
    stage: str,
):
    """Повторяет выполнение операции при возникновении ошибки."""

    for attempt in range(retries + 1):
        try:
            return function()

        except Exception:
            if attempt >= retries:
                raise

            logger.warning(
                "%s: ошибка на попытке %d/%d. "
                "Повтор через %.1f сек.",
                stage,
                attempt + 1,
                retries + 1,
                retry_delay,
                exc_info=True,
            )

            time.sleep(retry_delay)


# ============================================================
# PROCESSING
# ============================================================

def process_record(
    record_id: str,
    decomposed_item: dict[str, Any],
    prepared_item: dict[str, Any],
    retries: int,
    retry_delay: float,
) -> dict[str, Any]:
    """Классифицирует один диалог и сравнивает его с эталоном."""

    output = {
    "id": record_id,
    "dialogue": "",
    "messages_count": 0,
    "criteria_count": 0,
    "golden": [],
    "classification": [],
    "exact_match": None,
    "matched_criteria": [],
    "mismatched_criteria": [],
    "status": "failed",
    "failed_stage": "",
    "error": "",
    }

    # --------------------------------------------------------
    # STAGE 1: INPUT VALIDATION
    # --------------------------------------------------------

    try:
        decomposition = parse_decomposed_dialog(
            decomposed_item,
            record_id,
        )

        classes, golden = extract_prepared_data(
            prepared_item,
            record_id,
        )

        output["dialogue"] = decomposition.dialogue
        output["messages_count"] = len(
            decomposition.dialog.messages
        )
        output["criteria_count"] = len(classes)

        output["golden"] = golden

    except Exception as error:
        output["failed_stage"] = "input"
        output["error"] = repr(error)
        return output

    # --------------------------------------------------------
    # STAGE 2: CLASSIFICATION
    # --------------------------------------------------------

    try:
        classifier = get_classifier()

        classification = execute_with_retries(
            function=lambda: classifier.classify(
                dialog=decomposition.dialog,
                premarkup_classes=classes,
            ),
            retries=retries,
            retry_delay=retry_delay,
            stage=f"id={record_id} classification",
        )

        output["classification"] = [
            item.model_dump(mode="json")
            for item in classification
        ]

    except Exception as error:
        output["failed_stage"] = "classification"
        output["error"] = repr(error)
        return output

    # --------------------------------------------------------
    # STAGE 3: GOLDEN VALIDATION + EXACT MATCH
    # --------------------------------------------------------

    try:
        golden_by_name = {
            item["name"]: str(item["answer"])
            for item in golden
        }

        predicted_by_name = {
            item["name"]: str(item["answer"])
            for item in output["classification"]
        }

        if set(golden_by_name) != set(predicted_by_name):
            raise ValueError(
                "Наборы критериев в предсказаниях "
                "и эталонной разметке не совпадают."
            )

        matched_criteria = []
        mismatched_criteria = []

        for name, golden_answer in golden_by_name.items():
            predicted_answer = predicted_by_name[name]

            if golden_answer == predicted_answer:
                matched_criteria.append(name)
            else:
                mismatched_criteria.append(name)

        # Полное совпадение всех критериев диалога.
        exact_match = len(mismatched_criteria) == 0

        output["exact_match"] = exact_match
        output["matched_criteria"] = matched_criteria
        output["mismatched_criteria"] = mismatched_criteria

    except Exception as error:
        output["failed_stage"] = "evaluation"
        output["error"] = repr(error)
        return output

    output["status"] = "completed"

    return output


# ============================================================
# METRICS
# ============================================================


def calculate_binary_metrics(
    tp: int,
    fp: int,
    fn: int,
    tn: int,
) -> dict[str, Any]:
    """Рассчитывает метрики бинарной классификации."""

    correct = tp + tn
    incorrect = fp + fn
    total = correct + incorrect

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    accuracy = correct / total if total else 0.0

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "correct": correct,
        "incorrect": incorrect,
        "total": total,
        "accuracy": round(accuracy, 4),
        "accuracy_percent": round(accuracy * 100, 2),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "support": tp + fn,
    }


def calculate_metrics(
    results: dict[int, dict[str, Any]],
    total: int,
    missing_decomposed_ids: list[str],
    missing_prepared_ids: list[str],
) -> dict[str, Any]:
    """Рассчитывает метрики по всем успешно классифицированным диалогам."""

    completed = [
        item
        for item in results.values()
        if item["status"] == "completed"
    ]

    failed = [
        item
        for item in results.values()
        if item["status"] == "failed"
    ]
    # --------------------------------------------------------
    # EXACT MATCH ACCURACY
    # --------------------------------------------------------

    matched_dialogs = sum(
        1
        for item in completed
        if item["exact_match"] is True
    )

    mismatched_dialogs = sum(
        1
        for item in completed
        if item["exact_match"] is False
    )

    evaluated_dialogs = len(completed)

    exact_match_accuracy = (
        matched_dialogs / evaluated_dialogs
        if evaluated_dialogs
        else 0.0
    )

    exact_match = {
        "matched_dialogs": matched_dialogs,
        "mismatched_dialogs": mismatched_dialogs,
        "total_dialogs": evaluated_dialogs,
        "accuracy": round(exact_match_accuracy, 4),
        "accuracy_percent": round(
            exact_match_accuracy * 100,
            2,
        ),
    }




    # --------------------------------------------------------
    # METRICS BY CRITERION
    # --------------------------------------------------------

    counters: dict[str, dict[str, int]] = {}

    for record in completed:
        golden_by_name = {
            item["name"]: str(item["answer"])
            for item in record["golden"]
        }

        predicted_by_name = {
            item["name"]: item["answer"]
            for item in record["classification"]
        }

        for name, golden_answer in golden_by_name.items():
            predicted_answer = predicted_by_name[name]

            if name not in counters:
                counters[name] = {
                    "TP": 0,
                    "FP": 0,
                    "FN": 0,
                    "TN": 0,
                }

            if golden_answer == "1" and predicted_answer == "1":
                counters[name]["TP"] += 1

            elif golden_answer == "0" and predicted_answer == "1":
                counters[name]["FP"] += 1

            elif golden_answer == "1" and predicted_answer == "0":
                counters[name]["FN"] += 1

            elif golden_answer == "0" and predicted_answer == "0":
                counters[name]["TN"] += 1

    per_criterion = {}

    for name, values in counters.items():
        per_criterion[name] = calculate_binary_metrics(
            tp=values["TP"],
            fp=values["FP"],
            fn=values["FN"],
            tn=values["TN"],
        )

    # --------------------------------------------------------
    # MICRO METRICS
    # --------------------------------------------------------

    total_tp = sum(item["TP"] for item in counters.values())
    total_fp = sum(item["FP"] for item in counters.values())
    total_fn = sum(item["FN"] for item in counters.values())
    total_tn = sum(item["TN"] for item in counters.values())

    micro = calculate_binary_metrics(
        tp=total_tp,
        fp=total_fp,
        fn=total_fn,
        tn=total_tn,
    )

    # --------------------------------------------------------
    # MACRO METRICS
    # --------------------------------------------------------

    macro = {}

    for metric_name in (
        "precision",
        "recall",
        "f1",
        "accuracy",
    ):
        values = [
            item[metric_name]
            for item in per_criterion.values()
        ]

        macro[metric_name] = round(
            sum(values) / len(values),
            4,
        ) if values else 0.0

    # --------------------------------------------------------
    # PROCESSING STATISTICS
    # --------------------------------------------------------

    failed_by_stage = {}

    for item in failed:
        stage = item["failed_stage"] or "unknown"
        failed_by_stage[stage] = (
            failed_by_stage.get(stage, 0) + 1
        )

    metrics = {
        "processing": {
            "total_decomposed": total,
            "total_prepared": total,
            "matched_ids": len(results),
            "completed": len(completed),
            "failed": len(failed),
            "completion_rate": round(
                len(completed) / len(results),
                4,
            ) if results else 0.0,
            "failed_by_stage": failed_by_stage,
            "missing_from_decomposed": missing_decomposed_ids,
            "missing_from_prepared": missing_prepared_ids,
        },
        "classification": {
            "evaluated_dialogs": len(completed),
            "evaluated_criterion_instances": sum(
                item["total"]
                for item in per_criterion.values()
            ),
            "micro": micro,
            "macro": macro,
            "per_criterion": per_criterion,
            "exact_match": exact_match,
        },
    }

    return metrics


# ============================================================
# OUTPUT
# ============================================================

def atomic_write_json(
    data: Any,
    path: Path,
) -> None:
    """Атомарно сохраняет JSON."""

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
        )

    temporary_path.replace(path)


def save_results(
    results: dict[int, dict[str, Any]],
    csv_path: Path,
    json_path: Path,
) -> None:
    """Сохраняет результаты в JSON и CSV."""

    ordered_results = [
        results[index]
        for index in sorted(results)
    ]

    # Полный JSON.
    atomic_write_json(
        ordered_results,
        json_path,
    )

    # Компактная таблица CSV.
    csv_rows = []

    for item in ordered_results:
        csv_rows.append({
            "id": item["id"],
            "messages_count": item["messages_count"],
            "criteria_count": item["criteria_count"],
            "golden": json.dumps(
                item["golden"],
                ensure_ascii=False,
            ),
            "classification": json.dumps(
                item["classification"],
                ensure_ascii=False,
            ),
            "status": item["status"],
            "failed_stage": item["failed_stage"],
            "error": item["error"],
            "exact_match": item["exact_match"],
            "matched_criteria": json.dumps(
                item["matched_criteria"],
                ensure_ascii=False,
            ),
            "mismatched_criteria": json.dumps(
                item["mismatched_criteria"],
                ensure_ascii=False,
            ),
        })

    csv_path.parent.mkdir(parents=True, exist_ok=True)

    dataframe = pd.DataFrame(csv_rows)

    temporary_path = csv_path.with_suffix(
        csv_path.suffix + ".tmp"
    )

    dataframe.to_csv(
        temporary_path,
        index=False,
        encoding="utf-8-sig",
    )

    temporary_path.replace(csv_path)


def save_metrics(
    results: dict[int, dict[str, Any]],
    metrics_path: Path,
    total: int,
    missing_decomposed_ids: list[str],
    missing_prepared_ids: list[str],
) -> None:
    """Сохраняет статистику обработки и метрики классификации."""

    metrics = calculate_metrics(
        results=results,
        total=total,
        missing_decomposed_ids=missing_decomposed_ids,
        missing_prepared_ids=missing_prepared_ids,
    )

    atomic_write_json(
        metrics,
        metrics_path,
    )

    logger.info(
        "Обработка: completed=%d, failed=%d",
        metrics["processing"]["completed"],
        metrics["processing"]["failed"],
    )

    logger.info(
        "Micro F1=%.4f | Micro Precision=%.4f | Micro Recall=%.4f",
        metrics["classification"]["micro"]["f1"],
        metrics["classification"]["micro"]["precision"],
        metrics["classification"]["micro"]["recall"],
    )

    exact_match = metrics["classification"]["exact_match"]

    logger.info(
        "Exact Match Accuracy=%.2f%% | "
        "Matched=%d | Mismatched=%d | Total=%d",
        exact_match["accuracy_percent"],
        exact_match["matched_dialogs"],
        exact_match["mismatched_dialogs"],
        exact_match["total_dialogs"],
    )


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Классификация готовых декомпозированных "
            "банковских диалогов."
        )
    )

    parser.add_argument(
        "--decomposed",
        type=Path,
        default=DEFAULT_DECOMPOSED,
        help="JSON с декомпозированными диалогами.",
    )

    parser.add_argument(
        "--prepared",
        type=Path,
        default=DEFAULT_PREPARED,
        help="JSON с part_system_prompt и эталонным result.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Путь к итоговому CSV.",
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
        help="Количество повторных попыток.",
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
        help="Сохранять результаты после каждых N диалогов.",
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

    # --------------------------------------------------------
    # LOAD FILES
    # --------------------------------------------------------

    decomposed_records = load_json_array(
        args.decomposed
    )

    prepared_records = load_json_array(
        args.prepared
    )

    decomposed_by_id = build_id_index(
        decomposed_records,
        "decomposed",
    )

    prepared_by_id = build_id_index(
        prepared_records,
        "prepared",
    )

    decomposed_ids = set(decomposed_by_id)
    prepared_ids = set(prepared_by_id)

    missing_prepared_ids = sorted(
        decomposed_ids - prepared_ids
    )

    missing_decomposed_ids = sorted(
        prepared_ids - decomposed_ids
    )

    matched_ids = sorted(
        decomposed_ids & prepared_ids
    )

    logger.info(
        "Декомпозированных диалогов: %d",
        len(decomposed_ids),
    )

    logger.info(
        "Подготовленных записей: %d",
        len(prepared_ids),
    )

    logger.info(
        "Совпадающих id: %d",
        len(matched_ids),
    )

    if missing_prepared_ids:
        logger.warning(
            "Отсутствуют в prepared: %d",
            len(missing_prepared_ids),
        )

    if missing_decomposed_ids:
        logger.warning(
            "Отсутствуют в decomposed: %d",
            len(missing_decomposed_ids),
        )

    if not matched_ids:
        raise ValueError(
            "Не найдено ни одного совпадающего id "
            "между входными файлами."
        )

    # --------------------------------------------------------
    # OUTPUT PATHS
    # --------------------------------------------------------

    csv_path = args.output

    json_path = args.output.with_suffix(".json")

    metrics_path = args.output.with_name(
        f"{args.output.stem}_metrics.json"
    )

    logger.info("CSV: %s", csv_path)
    logger.info("JSON: %s", json_path)
    logger.info("Metrics: %s", metrics_path)

    # --------------------------------------------------------
    # PARALLEL PROCESSING
    # --------------------------------------------------------

    results: dict[int, dict[str, Any]] = {}

    total = len(matched_ids)

    logger.info(
        "Начало классификации: диалогов=%d, workers=%d",
        total,
        args.workers,
    )

    with ThreadPoolExecutor(
        max_workers=args.workers
    ) as executor:

        futures = {
            executor.submit(
                process_record,
                record_id,
                decomposed_by_id[record_id],
                prepared_by_id[record_id],
                args.retries,
                args.retry_delay,
            ): index
            for index, record_id in enumerate(matched_ids)
        }

        for completed_count, future in enumerate(
            as_completed(futures),
            start=1,
        ):
            index = futures[future]
            record_id = matched_ids[index]

            try:
                result = future.result()

            except Exception as error:
                logger.exception(
                    "Необработанная ошибка для id=%s",
                    record_id,
                )
                

                result = {
                    "id": record_id,
                    "dialogue": "",
                    "messages_count": 0,
                    "criteria_count": 0,
                    "golden": [],
                    "classification": [],
                    "status": "failed",
                    "failed_stage": "pipeline",
                    "error": repr(error),
                    "exact_match": None,
                    "matched_criteria": [],
                    "mismatched_criteria": [],
                }

            results[index] = result

            logger.info(
                "[%d/%d] id=%s | status=%s | stage=%s",
                completed_count,
                total,
                record_id,
                result["status"],
                result["failed_stage"] or "-",
            )

            if completed_count % args.save_every == 0:
                save_results(
                    results,
                    csv_path,
                    json_path,
                )

                save_metrics(
                    results=results,
                    metrics_path=metrics_path,
                    total=total,
                    missing_decomposed_ids=missing_decomposed_ids,
                    missing_prepared_ids=missing_prepared_ids,
                )

    # --------------------------------------------------------
    # FINAL SAVE
    # --------------------------------------------------------

    save_results(
        results,
        csv_path,
        json_path,
    )

    save_metrics(
        results=results,
        metrics_path=metrics_path,
        total=total,
        missing_decomposed_ids=missing_decomposed_ids,
        missing_prepared_ids=missing_prepared_ids,
    )

    logger.info("Классификация завершена.")
    logger.info("Результаты CSV: %s", csv_path)
    logger.info("Результаты JSON: %s", json_path)
    logger.info("Метрики: %s", metrics_path)


if __name__ == "__main__":
    main()


# ============================================================
# EXAMPLE
# ============================================================

# python evaluate.py \
#     --decomposed decomp_dialog/pool_1_decomposed.json \
#     --prepared predicts/pool_1_prepared.json \
#     --output data/classification_results.csv \
#     --workers 5 \
#     --retries 2 \
#     --save-every 10
