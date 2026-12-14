"""Optional campus domain rules for the study assistant."""
from datetime import datetime, timedelta, timezone
import re

from .extraction import RuleExtractor

LOCAL = timezone(timedelta(hours=8))
COURSE = re.compile(r"(?:选了|选修了?|选课[：:]|回到|课程[：:])\s*([^，。；？！]{1,40}?)(?:的实验安排|[。；，]|$)")
DEADLINE = re.compile(r"(?:提交|截止|交付|实验|作业)")
DATE = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)")


class CourseExtractor(RuleExtractor):
    name = "course_deadlines_v1"
    anchor = COURSE
    reference = re.compile(r"这门课|该课|它的|本课程")
    due_words = re.compile(r"截止|交|到期")
    changes = re.compile(r"更正|改为|改到|延期|推迟|提前|调整|现在")

    def extract(self, text, user_id, now=None, context=None):
        date = DATE.search(text)
        if date and DEADLINE.search(text) and self.reference.search(text) and self.due_words.search(text):
            # Only the immediately preceding explicit course mention resolves a pronoun.
            anchor = self.anchor.search(context[-1]) if context else None
            if anchor and len(DATE.findall(text)) == 1 and not re.search(r"取消|无需|不用|不是|不再", text):
                try:
                    due = datetime.strptime(date[1], "%Y-%m-%d").date().isoformat()
                except ValueError:
                    pass
                else:
                    return [dict(content=text, kind="fact", subject=anchor[1].strip(),
                                 predicate="实验截止日期" if "作业" not in text else "作业截止日期",
                                 object=due, event_time=due + "T00:00:00+08:00",
                                 correction=bool(self.changes.search(text)))]
        return super().extract(text, user_id, now, context)


class StudyExtractor(CourseExtractor):
    """Resolve references to assignments immediately after a course introduction."""
    name = "course_deadlines_v4"
    anchor = re.compile(
        r"(?:选了|选修课叫|选修了?|选课[：:]|回到|课程[：:]|在修|课程表上新加了|开始学|报名了)"
        r"\s*([^，。；？！]{1,40}?)(?:的实验安排|的作业安排|[。；，]|$)")
    reference = re.compile(r"这门课|该课|它的|本课程|这份报告|这次(?:实验|作业)|第[一二三四五六七八九十\d]+次实验")
    due_words = re.compile(r"截止|交|到期|延期|延到|顺延|推迟|改至|收件|暂定.+收")
    changes = re.compile(r"更正|改[为到至期在]|延期|延到|延长[到至]|顺延|推迟|提前|调整|现在|变更为|变成|新截止日|为新的?提交期限")
    chinese_date = re.compile(r"(\d{4})年(\d{1,2})月(\d{1,2})日")
    transition = re.compile(
        r"(?:从|由|原定于?)\s*" + DATE.pattern + r"\s*(?:提交|交)?\s*[，,]?\s*(?:现在|现)?"
        r"(?:改[到至为在]|调整[到至为]|顺延[到至]|推迟?[到至]|变成|变更为|提前[到至])\s*(?=" + DATE.pattern + r")")
    tentative = re.compile(r"可能|也许|尚未确定|待确认|拟定|暂定|考虑|尚未批准|是否|吗|[?？]")
    ordinal = re.compile(r"第[一二三四五六七八九十\d]+次")

    def extract(self, text, user_id, now=None, context=None):
        normalized = self.chinese_date.sub(
            lambda m: f"{m[1]}-{int(m[2]):02d}-{int(m[3]):02d}", text)
        if not (context and self.anchor.search(context[-1]) and self.reference.search(text)
                and DEADLINE.search(text) and self.due_words.search(text)):
            return super().extract(text, user_id, now, context)
        dates = DATE.findall(normalized)
        if not dates:
            return super().extract(text, user_id, now, context)
        if len(dates) == 2:
            normalized = self.transition.sub("改至", normalized)
        ordinals = set(self.ordinal.findall(text))
        try:
            for date in dates:
                datetime.strptime(date, "%Y-%m-%d")
        except ValueError:
            return []
        if (len(DATE.findall(normalized)) != 1 or len(ordinals) > 1
                or re.search(r"取消|无需|不用|不是|不再|没有|并未|未曾|[未不](?:改|延|推|调整)", text)):
            return [dict(content=text, kind="episode", subject=user_id, predicate="经历",
                         object=text, topic="课程通知", uncertain=True)]
        items = super().extract(normalized, user_id, now, context)
        for item in items:
            if item["kind"] == "fact" and item["predicate"].endswith("截止日期"):
                item["content"] = text
                if ordinals:
                    item["condition"] = next(iter(ordinals))
                if self.tentative.search(text):
                    item["uncertain"] = True
        return items


def history_at(text, now):
    """Resolve an explicit 'recorded on' date in campus local time."""
    day = re.search(r"(?:(\d{4})年)?(\d{1,2})月(\d{1,2})日(?:记下|记录|登记|当时)", text)
    if not day:
        return now
    today = datetime.fromisoformat(now).astimezone(LOCAL)
    try:
        end = datetime(int(day[1] or today.year), int(day[2]), int(day[3]),
                       23, 59, 59, 999999, tzinfo=LOCAL)
    except ValueError:
        return now
    return min(today, end).isoformat()
