# Benchmark data

The Restaurant and Laptop folders contain the SemEval aspect-level XML files with implicit-sentiment annotations. The benchmark runner uses the extracted test CSVs with the columns `text`, `aspect_term`, `polarity`, and `is_implicit`. Each row represents a review and target aspect. The three-class benchmark excludes only aspect terms labeled `conflict`.

| Domain | ESA | ISA | Excluded conflict |
| --- | ---: | ---: | ---: |
| Laptop | 463 | 175 | 16 |
| Restaurant | 853 | 267 | 14 |

Run `python scripts/extract_test_csv.py` from the repository root to regenerate the two test CSVs from the XML. The paper's SCR runner uses the two test CSVs and the domain-specific pools under `few_shot/`. The training splits and the Vietnamese file are not used by the runner. New inference results go to the ignored `outputs/` directory by default.
