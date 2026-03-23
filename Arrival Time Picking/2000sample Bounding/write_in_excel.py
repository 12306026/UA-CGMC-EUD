from openpyxl import Workbook
import pandas as pd

def write_in_excel(pd, file):
    wb = Workbook()
    ws = wb.create_sheet()
    for x, row in enumerate(pd):
        for y, column in enumerate(row):
            a = ws.cell(row=x + 1, column=y + 1)
            a.value = column
    wb.save(file)
