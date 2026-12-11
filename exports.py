import json
import pandas as pd
from evaluation import CATEGORIES
import matplotlib.pyplot as plt


def export_results(chosen, name, OUT, MODELS, MODES, row_path):
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    records = [
        json.loads(row_path(mid, t, mode).read_text())
        for mid in MODELS
        for t in chosen
        for mode in MODES
    ]
    df = pd.DataFrame(records)
    assert len(df) == len(chosen) * len(MODES) * len(MODELS)
    assert not df.duplicated(["model", "id", "mode"]).any()
    df["correct_after_fence_removal"] = df.correct | df.format_only_fence
    df["hit_token_cap"] = df.finish.eq("limit")
    df.to_json(
        folder / "answers.jsonl", orient="records", lines=True, force_ascii=False
    )

    def summary(by):
        return df.groupby(by, as_index=False, sort=False).agg(
            n=("id", "size"),
            passed=("correct", "sum"),
            accuracy=("correct", "mean"),
            valid_json_schema=("schema_valid", "mean"),
            after_fence=("correct_after_fence_removal", "mean"),
            at_token_cap=("hit_token_cap", "sum"),
        )

    total = summary(["model", "mode"])
    total.to_csv(folder / "summary.csv", index=False)
    summary(["model", "mode", "category"]).to_csv(
        folder / "by_category.csv", index=False
    )
    comparison, changes, decoding = [], [], []
    for mid, group in df.groupby("model", sort=False):
        paired = group.pivot(index="id", columns="mode", values="correct")
        b, c = paired["baseline"], paired["constrained"]
        errors = int((~b).sum())
        gained = int((~b & c).sum())
        fences = int(group[group["mode"] == "baseline"]["format_only_fence"].sum())
        decoding.append(
            dict(
                model=mid,
                baseline_errors=errors,
                corrected=gained,
                regressed=int((b & ~c).sum()),
                format_only_fences=fences,
                corrected_share=gained / errors if errors else None,
                fence_share=fences / errors if errors else None,
            )
        )
    for mode in MODES:
        side = df[df["mode"] == mode]
        for small, big in zip(list(MODELS)[:-1], list(MODELS)[1:]):
            a = side[side.model == small].set_index("id")
            b = side[side.model == big].set_index("id").loc[a.index]
            gain, loss = ~a.correct & b.correct, a.correct & ~b.correct
            for category in ("ALL", *CATEGORIES):
                mask = (
                    a.category.notna() if category == "ALL" else a.category.eq(category)
                )
                ng, nl, n = (
                    int(gain[mask].sum()),
                    int(loss[mask].sum()),
                    int(mask.sum()),
                )
                comparison.append(
                    dict(
                        mode=mode,
                        smaller=small,
                        larger=big,
                        category=category,
                        n=n,
                        gained=ng,
                        lost=nl,
                        delta_pp=round(100 * (ng - nl) / n, 2),
                    )
                )
            for key in a.index[gain | loss]:
                changes.append(
                    dict(
                        id=key,
                        category=a.at[key, "category"],
                        mode=mode,
                        smaller=small,
                        larger=big,
                        change="gained" if gain[key] else "lost",
                        small_raw=a.at[key, "raw"],
                        large_raw=b.at[key, "raw"],
                    )
                )
    pd.DataFrame(decoding).to_csv(folder / "paired.csv", index=False)
    comp = pd.DataFrame(comparison)
    comp.to_csv(folder / "size_comparison.csv", index=False)
    pd.DataFrame(
        changes,
        columns=[
            "id",
            "category",
            "mode",
            "smaller",
            "larger",
            "change",
            "small_raw",
            "large_raw",
        ],
    ).to_csv(folder / "size_cases.csv", index=False)
    lookup = {t["id"]: t for t in chosen}
    errors = df.loc[~df.correct].copy()
    errors["question"] = errors["id"].map(
        lambda key: lookup[key]["question"][0][0]["content"]
    )
    errors["gold"] = errors["id"].map(
        lambda key: json.dumps(lookup[key]["gold"], ensure_ascii=False)
    )
    errors.to_csv(folder / "errors.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for mode in MODES:
        line = total[total["mode"] == mode].set_index("model").loc[list(MODELS)]
        ax.plot([0.6, 1.7, 4, 8], 100 * line.accuracy, marker="o", label=mode)
    ax.set(
        xlabel="Qwen3 parameters (billions)",
        ylabel="Strict task accuracy (%)",
        ylim=(-3, 103),
        xticks=[0.6, 1.7, 4, 8],
        title=f"BFCL · {len(chosen)} tasks · NF4",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "accuracy.png", dpi=160)

    plt.close(fig)
    print(total.to_string(index=False))
    print("Results:", folder)
