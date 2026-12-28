"""Run from the project folder: python -m evaluation.run_eval

1. Retrieval: is the right policy section in the top results? (no API key needed)
2. LLM alone vs the rules engine on 30 cases. (needs GROQ_API_KEY)
"""
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from air_refund import prompts
from air_refund.graph import format_evidence
from air_refund.llm import GroqLLM
from air_refund.models import DirectVerdict, FlightFacts
from air_refund.rag import build_index
from air_refund.rules import check_refund

from .cases import CASES, QUESTIONS


def main():
    load_dotenv()
    index = build_index()
    report = {"search_mode": index.mode}
    ranks = []
    for question, wanted in QUESTIONS:
        ids = [c.id for c in index.search(question, k=5)]
        ranks.append(ids.index(wanted) + 1 if wanted in ids else None)
        print(f"  rank {ranks[-1] or 'miss':<5} {wanted:<18} {question}")
    report["hit_at_1"] = sum(r == 1 for r in ranks) / len(ranks)
    report["hit_at_5"] = sum(r is not None for r in ranks) / len(ranks)
    print(f"Retrieval ({index.mode}): hit@1 {report['hit_at_1']:.0%}, hit@5 {report['hit_at_5']:.0%}\n")

    if key := os.getenv("GROQ_API_KEY"):
        llm, evidence = GroqLLM(key), format_evidence(index.chunks)
        rules_ok = llm_ok = errors = 0
        for name, facts, expected in CASES:
            facts = FlightFacts(**facts)
            rules = check_refund(facts).status
            try:
                verdict = llm.structured([
                    {"role": "system", "content": prompts.DIRECT},
                    {"role": "user", "content": f"EVIDENCE\n{evidence}\n\nFACTS\n{facts.model_dump_json()}"},
                ], DirectVerdict).status
            except Exception as error:
                verdict, errors = f"error: {type(error).__name__}", errors + 1
            rules_ok += rules == expected
            llm_ok += verdict == expected
            if verdict != expected:
                print(f"  LLM differs: {name}\n    expected {expected}, got {verdict}")
            time.sleep(20)  # each call sends every policy; stay under free per-minute token limits
        answered = len(CASES) - errors
        report |= {"model": llm.model, "cases": len(CASES), "rules_correct": rules_ok, "llm_correct": llm_ok, "llm_errors": errors}
        print(f"Rules engine: {rules_ok}/{len(CASES)} correct. LLM alone: {llm_ok}/{answered} correct ({errors} calls failed).")
    else:
        print("Set GROQ_API_KEY to compare the LLM with the rules engine.")
    Path(__file__).with_name("results.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
