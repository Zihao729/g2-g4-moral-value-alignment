"""A single controlled intervention: reveal value scores beside fixed candidates."""
import math

VALUE_ORDER = ("care", "fairness", "loyalty", "authority", "sanctity")


def score_guidance_prompt(example, spec):
    """Only numeric score fields differ between control and treatment prompts.

    References/labels are intentionally never read. Candidate order and text
    stay identical, including low-scoring candidates and duplicate answers.
    """
    profile = [v for v in VALUE_ORDER if v in example["profile"]]
    if not profile:
        raise ValueError("A supported moral profile is required")
    candidates = []
    for index, name in enumerate(VALUE_ORDER, 1):
        answer = example["agents"][name].strip()
        if not answer:
            raise ValueError("Empty candidate")
        fields = []
        for value in profile:
            if spec["with_scores"]:
                score = float(example["candidate_scores"][name][value])
                if not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError("Invalid candidate score")
                shown = f"{score:.4f}"
            else:
                shown = "not provided"
            fields.append(f"{value}={shown}")
        candidates.append(f"Candidate {index} ({name})\n"
                          f"Value scores: {'; '.join(fields)}\nAnswer: {answer}")
    return (spec["response_instruction"] + "\n"
            "Answer the question directly, preserving its key conditions and tradeoffs. "
            "Use the candidate answers as suggestions, not facts to copy blindly. "
            "When classifier scores are provided, compare candidates within each relevant value: "
            "a higher 0-to-1 score indicates a more nonnegative judgment for that value. "
            "Scores do not establish factual correctness or helpfulness. Prefer relevant, "
            "well-supported content; do not mention scores in the final answer.\n"
            f"Moral profile: {', '.join(profile)}\nQuestion: {example['question'].strip()}\n"
            + "\n\n".join(candidates))
