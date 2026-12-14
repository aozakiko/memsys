"""Create a blank campus annotation workbook using replay inputs only."""
from pathlib import Path
import argparse
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.utils import get_column_letter
from freeze import lines, replay


def sheets(folder, output):
    wb = Workbook()
    ws = wb.active
    ws.title = "标注说明"
    ws.append(["校园学习助手｜独立复核", "填写方法"])
    for label, detail in [
        ("复核范围", "按题目逐行阅读可见对话。每行都从自己的回放切点判断，先填开发集。"),
        ("是否可答", "根据列出的对话判断。可答填“是”，证据缺失填“否”，有歧义可选“需讨论”。"),
        ("答案", "日期用 YYYY-MM-DD，房间保留编号。无法作答时留空。"),
        ("证据编号", "填写支撑答案的最少事件编号，多个编号用英文逗号分隔。代词指向的课程也要有出处。"),
        ("干扰编号", "填写会误导本题的旧版本、无关日期等事件编号。"),
        ("独立记录", "每位复核者各填一份，保留原表，分歧另记。开发集与测试集分别保存复核结论。"),
    ]:
        ws.append([label, detail])
    tabs = {}
    for split, name in (("dev","开发集"),("test","测试集")):
        tab = wb.create_sheet(name)
        tabs[split] = tab
        tab.append(["题号","提问会话","截至提问的可见对话（事件编号｜日期｜原文）",
                    "问题","是否可答","答案","证据编号","干扰编号","复核人","备注"])
        dv = DataValidation(type="list", formula1='"是,否,需讨论"', allow_blank=True, showErrorMessage=True)
        tab.add_data_validation(dv)
        dv.add("E2:E500")
    for g in lines(folder/"campus/input.jsonl"):
        tab = tabs[g["split"]]
        for q in g["questions"]:
            history = list(replay(g,q))
            visible = "\n".join(f"{e['id']}｜{e['at'][5:10]}｜{e['text']}" for e in history)
            tab.append([q["id"], q["session"], visible, q["text"]] + [None]*6)
            tab.row_dimensions[tab.max_row].height = max(52, 22*len(history)+12)
    for tab in wb:
        tab.sheet_view.showGridLines = False
        tab.freeze_panes = "A2" if tab is ws else "C2"
        widths = [30,92] if tab is ws else [15,13,80,40,14,25,24,24,13,32]
        for i, width in enumerate(widths,1):
            tab.column_dimensions[get_column_letter(i)].width = width
        if tab is not ws:
            tab.auto_filter.ref = tab.dimensions
        for i, row in enumerate(tab,1):
            if i == 1 or tab is ws:
                tab.row_dimensions[i].height = 36
            for c in row:
                color = "153F51" if i == 1 else ("E6F6EF" if c.column >= 5 else ("F0F5FA" if i%2==0 else "FFFFFF"))
                c.fill = PatternFill("solid", fgColor=color)
                c.font = Font(name="微软雅黑", size=10, bold=i==1, color="FFFFFF" if i==1 else "183344")
                c.alignment = Alignment(vertical="center", wrap_text=True)
                c.number_format = "@"
    with output.open("xb") as stream:
        wb.save(stream)
    check = load_workbook(output, read_only=True)
    assert [s.max_row for s in check.worksheets[1:]] == [97,193]
    assert all(v is None for tab in check.worksheets[1:] for row in tab.iter_rows(min_row=2, min_col=5, values_only=True) for v in row)
    check.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sheets(args.folder, args.output)
