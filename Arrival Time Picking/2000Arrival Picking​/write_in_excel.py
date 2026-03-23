from openpyxl import Workbook
import pandas as pd


def write_in_excel(pd, file, sheet_name='sheet1'):
    wb = Workbook()
    ws = wb.create_sheet(sheet_name)
    for x, row in enumerate(pd.values):
        for y, column in enumerate(row):
            a = ws.cell(row=x + 1, column=y + 1)
            a.value = column
    wb.save(file)
