"""Snapshot-derived validity postings by partition and lifecycle status."""
from bisect import bisect_right
from collections import defaultdict
from math import inf
from operator import itemgetter


class _IntervalPosting:
    def __init__(self, intervals):
        self.ids = tuple(row[2] for row in intervals)
        self.starts = tuple(sorted(intervals, key=itemgetter(0)))
        self.ends = tuple(sorted(intervals, key=itemgetter(1)))

    def at(self, instant):
        # An interval is eligible if its start is at or before the instant
        # and its end is strictly later. Scan only the smaller endpoint slice.
        started = bisect_right(self.starts, instant, key=itemgetter(0))
        expired = bisect_right(self.ends, instant, key=itemgetter(1))
        if started == len(self.ids) and expired == 0:
            return self.ids
        if started <= len(self.ids) - expired:
            return (mid for _, end, mid in self.starts[:started] if end > instant)
        return (mid for start, _, mid in self.ends[expired:] if start <= instant)


class ValidityIndex:
    def __init__(self, memories):
        postings = defaultdict(list)
        for memory in memories:
            if memory.status not in {"active", "superseded", "archived"}:
                continue
            partition = self._key(memory.user_id, memory.session_id, memory.shared, memory.status)
            end = inf if memory.valid_to is None else memory.valid_to
            postings[partition].append((memory.valid_from, end, memory.id))
        self._postings = {key: _IntervalPosting(rows) for key, rows in postings.items()}

    @staticmethod
    def _key(user_id, session_id, shared, status):
        return user_id, bool(shared), None if shared else session_id, status

    def visible_groups(self, user_id, session_id, instant, *, historical, include_archived):
        statuses = ["active"]
        if historical:
            statuses.append("superseded")
        if include_archived:
            statuses.append("archived")
        for status in statuses:
            for shared in (False, True):
                posting = self._postings.get(self._key(user_id, session_id, shared, status))
                if posting is not None:
                    yield posting.at(instant)

    def visible_ids(self, *args, **kwargs):
        for group in self.visible_groups(*args, **kwargs):
            yield from group
