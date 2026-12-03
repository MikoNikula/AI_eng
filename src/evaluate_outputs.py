import csv
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import EvaluationDataset, evaluate
from ragas.metrics import (
    AnswerAccuracy,
    Faithfulness,
    FactualCorrectness,
    LLMContextPrecisionWithoutReference,
    ResponseRelevancy,
)
from ragas import SingleTurnSample
from ragas.run_config import RunConfig


def main() -> None:
    load_dotenv()
    raw_path = Path("data/raw_responses/responses.jsonl")
    if not raw_path.exists():
        raise FileNotFoundError(f"Run src/run_evaluation.py first; missing {raw_path}")

    rows = [
        json.loads(line)
        for line in raw_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    judge = ChatOpenAI(
        model=os.environ["LEHMUS_LARGE_MODEL"],
        api_key=os.environ["LEHMUS_API_KEY"],
        base_url=os.environ["LEHMUS_API_BASE_URL"],
        temperature=0,
        timeout=180,
        max_retries=1,
    )
    embeddings = OpenAIEmbeddings(
        model=os.environ["LEHMUS_EMBEDDING_MODEL"],
        api_key=os.environ["LEHMUS_API_KEY"],
        base_url=os.environ["LEHMUS_API_BASE_URL"],
        check_embedding_ctx_length=True,
    )

    samples = []
    for row in rows:
        if row.get("chat_status") != 200:
            continue
        samples.append(
            SingleTurnSample(
                user_input=row["question"],
                response=row["answer"],
                retrieved_contexts=row["contexts"],
                reference=row["reference_answer"],
            )
        )

    dataset = EvaluationDataset(samples=samples)
    result = evaluate(
        dataset=dataset,
        metrics=[
            Faithfulness(),
            ResponseRelevancy(),
            LLMContextPrecisionWithoutReference(),
            FactualCorrectness(),
            AnswerAccuracy(),
        ],
        llm=judge,
        embeddings=embeddings,
        run_config=RunConfig(max_workers=4),
        raise_exceptions=False,
        show_progress=True,
    )

    output_dir = Path("data/results")
    output_dir.mkdir(parents=True, exist_ok=True)
    result.to_pandas().to_csv(output_dir / "ragas_results.csv", index=False)

    scores = result.to_pandas().select_dtypes(include="number").mean(numeric_only=True)
    print("Ragas mean scores:")
    for metric, score in scores.items():
        print(f"{metric}: {score:.4f}")


if __name__ == "__main__":
    main()
