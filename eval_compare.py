#!/usr/bin/env python3
import os
import pandas as pd
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment

METRICS = ["PSNR", "SSIM", "LPIPS", "FID", "KID"]
HIGHER_BETTER = {"PSNR", "SSIM"}
LOWER_BETTER = {"LPIPS", "FID", "KID"}

def read_method_excel(filepath: str) -> pd.DataFrame:
    df = pd.read_excel(filepath)
    df["view"] = df["view"].astype(str).str.lower()

    metric_cols = [c for c in METRICS if c in df.columns]
    if not metric_cols:
        raise ValueError(f"No metric columns found in {filepath}. Expected any of {METRICS}")

    out = (
        df.groupby("view")[metric_cols]
          .mean(numeric_only=True)
          .reset_index()
    )
    out = out[out["view"].isin(["front_view", "back_view"])].copy()
    return out


def build_comparison(method_to_file: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    front_rows, back_rows = [], []

    for method, fp in method_to_file.items():
        stats = read_method_excel(fp)

        f = stats[stats["view"] == "front_view"]
        b = stats[stats["view"] == "back_view"]

        if len(f) == 1:
            front_rows.append({"Method": method, **{m: float(f.iloc[0][m]) for m in METRICS if m in f.columns}})
        if len(b) == 1:
            back_rows.append({"Method": method, **{m: float(b.iloc[0][m]) for m in METRICS if m in b.columns}})

    desired_order = ["ours", "kiss3dgen", "InstantMesh", "topiaXL", "trellis_glb"]

    front_df = pd.DataFrame(front_rows).set_index("Method")
    back_df  = pd.DataFrame(back_rows).set_index("Method")

    # keep your order; append any unexpected methods at the end
    front_order = [m for m in desired_order if m in front_df.index] + [m for m in front_df.index if m not in desired_order]
    back_order  = [m for m in desired_order if m in back_df.index]  + [m for m in back_df.index  if m not in desired_order]

    front_df = front_df.reindex(front_order)
    back_df  = back_df.reindex(back_order)

    return front_df, back_df


def write_bold_best_xlsx(front_df: pd.DataFrame, back_df: pd.DataFrame, outpath: str):
    wb = Workbook()
    wb.remove(wb.active)

    header_font = Font(bold=True)
    bold_font = Font(bold=True)
    center = Alignment(horizontal="center", vertical="center")

    def add_sheet(title: str, df: pd.DataFrame):
        ws = wb.create_sheet(title=title)
        cols = list(df.columns)

        ws.append(["Method"] + cols)
        for cell in ws[1]:
            cell.font = header_font
            cell.alignment = center

        # data rows
        df_reset = df.reset_index()
        for _, row in df_reset.iterrows():
            ws.append([row["Method"]] + [row.get(c, None) for c in cols])

        # number formatting + alignment
        for r in range(2, 2 + len(df_reset)):
            ws.cell(r, 1).alignment = Alignment(horizontal="left", vertical="center")
            for c in range(2, 2 + len(cols)):
                ws.cell(r, c).number_format = "0.000"
                ws.cell(r, c).alignment = center

        # bold best per metric
        # bold best per metric (robust: handles NaN + float rounding)
        for j, metric in enumerate(cols, start=2):
            # read values from the worksheet column
            raw_vals = [ws.cell(r, j).value for r in range(2, 2 + len(df_reset))]
            series = pd.to_numeric(pd.Series(raw_vals), errors="coerce")  # strings -> NaN

            # skip if no valid numbers
            if series.notna().sum() == 0:
                continue

            if metric in HIGHER_BETTER:
                best = series.max(skipna=True)
            elif metric in LOWER_BETTER:
                best = series.min(skipna=True)
            else:
                continue

            # IMPORTANT: use tolerance for float comparisons (bold all ties)
            tol = 1e-12
            is_best = np.isclose(series.to_numpy(dtype=float), float(best), rtol=0, atol=tol)

            for row_idx, flag in enumerate(is_best, start=2):
                if flag and not np.isnan(series.iloc[row_idx - 2]):
                    ws.cell(row_idx, j).font = bold_font


        # widths
        ws.column_dimensions["A"].width = 18
        for idx in range(2, 2 + len(cols)):
            col_letter = chr(ord("A") + idx - 1)
            ws.column_dimensions[col_letter].width = 10

    add_sheet("Front view", front_df)
    add_sheet("Back view", back_df)
    wb.save(outpath)

if __name__ == "__main__":
    # ✅ Edit these paths to your other method excel files
    method_to_file = {
        "ours":        "results_200/Ours.xlsx",
        "kiss3dgen":   "results_200/kiss3dgen.xlsx",
        "InstantMesh": "results_200/instantMesh.xlsx",
        "topiaXL":     "results_200/3Dtopia-XL.xlsx",
        "trellis_glb": "results_200/trellis_glb.xlsx",
    }
    

    front_df, back_df = build_comparison(method_to_file)
    print("Front view averages:\n", front_df)
    print("\nBack view averages:\n", back_df)

    outpath = "method_comparison_200.xlsx"
    write_bold_best_xlsx(front_df, back_df, outpath)
    print(f"\nSaved: {outpath}")
