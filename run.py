"""FloodWatch Agent: one entry point for every pipeline step.

    python run.py hsp                     decode radar rainfall -> drainage units
    python run.py ldaps                   decode forecast rainfall -> drainage units
    python run.py labels                  flood labels from the flood-trace survey
    python run.py features                merge into one table per unit and day
    python run.py train watch|warning     train one tier (4-model ensemble + SHAP)
    python run.py evaluate watch|warning  ROC / PR curves, SHAP figures, notes
    python run.py dashboard 2022-08-27    HTML dashboard card for one date
    python run.py ask "What's the flood risk on 2022-08-27?"
"""
import sys


def main(argv: list[str]) -> None:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return
    step, args = argv[0], argv[1:]

    if step == "hsp":
        from floodwatch.data import hsp_to_units
        hsp_to_units.main()
    elif step == "ldaps":
        from floodwatch.data import ldaps_to_units
        ldaps_to_units.main()
    elif step == "labels":
        from floodwatch.data import build_labels
        build_labels.main()
    elif step == "features":
        from floodwatch.data import build_feature_table
        build_feature_table.main()
    elif step == "train":
        from floodwatch.models import train
        train.main(args[0])
    elif step == "evaluate":
        from floodwatch.models import evaluate
        evaluate.main(args[0])
    elif step == "dashboard":
        from floodwatch.agent import dashboard
        print(f"wrote {dashboard.build_dashboard(args[0])}")
    elif step == "ask":
        from floodwatch.agent import llm_agent
        print(llm_agent.run(" ".join(args) or "What's the flood risk on 2022-08-27?"))
    else:
        sys.exit(f"unknown step: {step}\n{__doc__}")


if __name__ == "__main__":
    main(sys.argv[1:])
