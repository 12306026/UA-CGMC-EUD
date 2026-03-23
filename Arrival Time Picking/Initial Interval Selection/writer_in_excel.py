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

# pd = pd.DataFrame({
#     'weight': pd.Series([68, 83, 112], index=['alice', 'bob', 'charles']),
#     'birthyear': pd.Series([1984, 1985, 1992], index=['bob', 'alice', 'charles'], name='year'),
#     'children': pd.Series([0, 3], index=['charles', 'bob']),
#     'hobby': pd.Series(['Biking', 'Dancing'], index=['alice', 'bob']),
# }
# )
# print(pd)
#
# write_in_excel(pd,file='F:\data/try.xlsx')