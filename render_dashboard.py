"""Собирает наглядный HTML-дашборд из готового report.md без внешних зависимостей.

Сверху — итог и цифры, затем главные блокирующие дефекты и вопросы для уточнения,
ниже — фильтры, поиск и полный отчёт по разделам.
"""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path


def inline(text: str) -> str:
    value = html.escape(text)
    value = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", value)
    value = re.sub(r"`([^`]+)`", r"<code>\1</code>", value)
    return value


def plain(text: str) -> str:
    return re.sub(r"[*`#]", "", text).strip()


def cut(text: str, limit: int = 150) -> str:
    value = plain(text)
    return value if len(value) <= limit else value[: limit - 1].rstrip() + "…"


def md_to_html(md: str) -> str:
    lines = md.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue
        if re.match(r"^\s*---+\s*$", line):
            i += 1
            continue
        heading = re.match(r"^(#{1,4})\s+(.*)$", line)
        if heading:
            level = len(heading.group(1))
            out.append(f"<h{level}>{inline(heading.group(2))}</h{level}>")
            i += 1
            continue
        if line.lstrip().startswith("|") and i + 1 < len(lines) and re.match(
            r"^\s*\|[\s:|-]+\|\s*$", lines[i + 1]
        ):
            header = [c.strip() for c in line.strip().strip("|").split("|")]
            i += 2
            rows: list[list[str]] = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            out.append('<div class="table-wrap"><table><thead><tr>')
            out.extend(f"<th>{inline(c)}</th>" for c in header)
            out.append("</tr></thead><tbody>")
            for row in rows:
                out.append("<tr>")
                out.extend(f"<td>{inline(c)}</td>" for c in row)
                out.append("</tr>")
            out.append("</tbody></table></div>")
            continue
        item = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", line)
        if item:
            indent = min(len(item.group(1)), 6)
            content = item.group(3)
            severity = next(
                (s for s in ("blocker", "major", "minor") if f"**{s}**" in content), ""
            )
            cls = "finding" if severity else ""
            out.append(
                f'<div class="li {cls}" data-sev="{severity}" '
                f'style="padding-left:{indent * 14}px">{inline(content)}</div>'
            )
            i += 1
            continue
        paragraph = [line.strip()]
        i += 1
        while i < len(lines):
            nxt = lines[i].rstrip()
            if (
                not nxt.strip()
                or re.match(r"^\s*(#{1,4})\s", nxt)
                or nxt.lstrip().startswith("|")
                or re.match(r"^\s*([-*]|\d+\.)\s", nxt)
                or re.match(r"^\s*---+\s*$", nxt)
            ):
                break
            paragraph.append(nxt.strip())
            i += 1
        out.append("<p>" + inline(" ".join(paragraph)) + "</p>")
    return "\n".join(out)


def split_sections(md: str) -> dict[str, tuple[str, str]]:
    matches = list(re.finditer(r"(?m)^## (\d+)\. ([^\n]+)$", md))
    result: dict[str, tuple[str, str]] = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(md)
        result[match.group(1)] = (
            match.group(2).strip(),
            md[match.end() : end],
        )
    return result


def get_verdict(sections: dict[str, tuple[str, str]]) -> str:
    body = sections.get("7", ("", ""))[1]
    match = re.search(r"(?m)^\*\*(.+?)\*\*\s*$", body)
    return cut(match.group(1), 180) if match else "Итог проверки — в разделе 7"


def get_top_findings(sections: dict[str, tuple[str, str]], limit: int = 3) -> list[tuple[str, str, str]]:
    body = sections.get("6", ("", ""))[1]
    rows = re.findall(r"(?m)^\|\s*(F-\d+)\s*\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|\s*$", body)
    return [(identifier, place.strip(), cut(essence, 140)) for identifier, place, _, essence in rows[:limit]]


def get_top_forks(sections: dict[str, tuple[str, str]], limit: int = 3) -> list[dict[str, str]]:
    body = sections.get("5", ("", ""))[1]
    blocks = re.split(r"(?m)^###\s+", body)[1:]
    forks: list[dict[str, str]] = []
    for block in blocks:
        title, _, rest = block.partition("\n")
        level = re.search(r"(?m)^-\s+\*\*Уровень:\*\*\s*(.+)$", rest)
        question = re.search(r"(?m)^-\s+\*\*Вопрос для уточнения:\*\*\s*(.+)$", rest)
        where = re.search(r"(?m)^-\s+\*\*Где:\*\*\s*(.+)$", rest)
        related = re.search(r"(?m)^-\s+\*\*Связанные находки:\*\*\s*(.+)$", rest)
        if not question:
            continue
        forks.append(
            {
                "title": plain(title),
                "level": plain(level.group(1)) if level else "",
                "question": plain(question.group(1)),
                "where": cut(where.group(1), 70) if where else "",
                "count": str(len(re.findall(r"F-\d+", related.group(1))) if related else 0),
            }
        )
    forks.sort(key=lambda f: (f["level"] != "частная", -int(f["count"])))
    return forks[:limit]


def section_cards(sections: dict[str, tuple[str, str]]) -> str:
    cards: list[str] = []
    for number, (title, body) in sections.items():
        cards.append(
            f'<section class="card" id="s{number}">'
            f"<h2>{inline(number + '. ' + title)}</h2>"
            f"{md_to_html(body)}</section>"
        )
    return "\n".join(cards)


def main() -> None:
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("report.md")
    target = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("dashboard.html")
    md = source.read_text(encoding="utf-8", errors="replace")

    title_match = re.search(r"(?m)^# (.+)$", md)
    title = title_match.group(1).strip() if title_match else "Отчёт о проверке требований"
    sections = split_sections(md)

    requirements = re.search(r"Число требований:\s*(\d+)", md)
    violations = re.search(r"Число нарушений:\s*(\d+)", md)
    counts: dict[str, str] = {}
    for severity in ("blocker", "major", "minor"):
        found = re.search(rf"{severity}\s*[-–—]\s*(\d+)", md)
        counts[severity] = found.group(1) if found else "0"

    meta_parts = []
    for label in ("Дата прогона", "Модель", "Входной файл"):
        found = re.search(rf"(?m)^- {re.escape(label)}:\s*(.+)$", md)
        if found:
            meta_parts.append(f"{label}: {inline(plain(found.group(1)))}")

    verdict = get_verdict(sections)
    top_findings = get_top_findings(sections)
    top_forks = get_top_forks(sections)

    finding_rows = "\n".join(
        f'<div class="row"><span class="num">{index}</span><div>'
        f'<p class="essence">{html.escape(essence)}</p>'
        f'<p class="where">{cut(place, 60)} · {html.escape(identifier)}</p>'
        f"</div></div>"
        for index, (identifier, place, essence) in enumerate(top_findings, 1)
    )
    fork_rows = "\n".join(
        f'<div class="fork"><p class="question">{html.escape(fork["question"])}</p>'
        f'<p class="where">{html.escape(fork["title"])}'
        f'{" · " + html.escape(fork["level"]) if fork["level"] else ""}'
        f'{" · " + html.escape(fork["where"]) if fork["where"] else ""}</p></div>'
        for fork in top_forks
    )
    short_titles = {
        "1": "Паспорт",
        "2": "Нарезка",
        "3": "По требованиям",
        "4": "По набору",
        "5": "Логика и развилки",
        "6": "Сводка",
        "7": "Итог",
    }
    nav = "\n".join(
        f'<a href="#s{number}">{number}. {html.escape(short_titles.get(number, title))}</a>'
        for number, (title, _) in sections.items()
    )

    page = f"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root {{ --bg:#eef2f7; --card:#fff; --text:#1b2430; --muted:#637286;
 --accent:#4f46e5; --blocker:#dc2626; --major:#d97706; --minor:#0891b2; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:#eef2f7; color:var(--text);
 font:15px/1.55 "Segoe UI",Arial,sans-serif; }}
.wrap {{ max-width:1180px; margin:0 auto; padding:22px 20px 60px; }}
header {{ border-left:5px solid var(--accent); padding:4px 0 4px 16px; margin-bottom:16px; }}
.kicker {{ color:var(--accent); font-size:13px; }}
h1 {{ margin:4px 0 6px; font-size:25px; }}
.meta {{ color:var(--muted); font-size:13px; }}
.verdict {{ background:#fff7f7; border:1px solid #fecdd3; border-left:4px solid var(--blocker);
 border-radius:12px; padding:14px 18px; font-size:16px; font-weight:600; margin-bottom:14px; }}
.verdict small {{ display:block; font-weight:400; font-size:13px; color:var(--muted); margin-top:4px; }}
.stats {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr));
 gap:10px; margin-bottom:14px; }}
.stat {{ background:var(--card); border-radius:12px; padding:12px 16px;
 box-shadow:0 4px 14px #1b24300d; border-top:3px solid var(--accent); }}
.stat b {{ display:block; font-size:26px; line-height:1.1; }}
.stat span {{ color:var(--muted); font-size:12.5px; }}
.stat.blocker {{ border-color:var(--blocker); }} .stat.major {{ border-color:var(--major); }}
.stat.minor {{ border-color:var(--minor); }}
.topgrid {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-bottom:14px; }}
@media (max-width:820px) {{ .topgrid {{ grid-template-columns:1fr; }} }}
.panel {{ background:var(--card); border-radius:12px; padding:14px 18px;
 box-shadow:0 4px 14px #1b24300d; }}
.panel h2 {{ margin:0 0 10px; font-size:16px; }}
.row {{ display:flex; gap:10px; padding:9px 0; border-top:1px solid #eef1f7; font-size:14px; }}
.row .num {{ flex:0 0 22px; height:22px; border-radius:50%; background:#fff1f2;
 color:var(--blocker); font-size:12px; font-weight:700; text-align:center; line-height:22px; }}
.row p {{ margin:0; }}
.row .essence {{ color:var(--text); }}
.row .where {{ color:var(--muted); font-size:12px; margin-top:2px; }}
.fork {{ border-top:1px solid #eef1f7; padding:9px 0; }}
.fork p {{ margin:0; font-size:14px; }}
.fork .where {{ color:var(--muted); font-size:12px; margin-top:3px; }}
nav.jump {{ display:flex; gap:7px; flex-wrap:wrap; margin-bottom:14px; }}
nav.jump a {{ background:var(--card); border:1px solid #dfe5ef; border-radius:8px;
 padding:6px 10px; font-size:12.5px; text-decoration:none; color:#3730a3; }}
.toolbar {{ display:flex; gap:8px; flex-wrap:wrap; align-items:center;
 background:var(--card); padding:10px 14px; border-radius:12px; margin-bottom:14px; }}
button {{ border:1px solid #d8dfea; background:#fff; color:var(--text);
 padding:7px 13px; border-radius:8px; cursor:pointer; font:inherit; font-size:13px; }}
button.active {{ background:var(--accent); color:#fff; border-color:var(--accent); }}
input {{ flex:1; min-width:180px; padding:8px 11px; border:1px solid #d8dfea;
 border-radius:8px; font:inherit; font-size:13px; }}
.card {{ background:var(--card); border-radius:12px; padding:18px 22px;
 margin-bottom:14px; box-shadow:0 4px 14px #1b24300d; }}
.card h2 {{ margin:0 0 10px; padding-bottom:8px; border-bottom:2px solid #eef1f7; font-size:19px; }}
.card h3 {{ margin:18px 0 6px; color:#3730a3; font-size:15px; }}
.table-wrap {{ overflow-x:auto; }}
table {{ border-collapse:collapse; width:100%; font-size:13px; }}
th,td {{ border:1px solid #e5eaf2; padding:6px 9px; text-align:left; vertical-align:top; }}
th {{ background:#f5f7fb; }}
code {{ background:#f1f3f9; padding:1px 4px; border-radius:4px; }}
.li {{ padding:4px 0 4px 14px; border-left:3px solid transparent; }}
.finding[data-sev="blocker"] {{ border-color:var(--blocker); background:#fef2f24d; }}
.finding[data-sev="major"] {{ border-color:var(--major); background:#fffbeb66; }}
.finding[data-sev="minor"] {{ border-color:var(--minor); background:#ecfeff66; }}
.up {{ position:fixed; right:18px; bottom:18px; background:var(--accent); color:#fff;
 padding:8px 12px; border-radius:9px; text-decoration:none; font-size:13px; }}
@media print {{ body {{ background:#fff; }} nav.jump,.toolbar,.up {{ display:none; }}
 .card {{ box-shadow:none; border:1px solid #ddd; }} }}
</style>
</head>
<body>
<div class="wrap" id="top">
<header>
 <div class="kicker">Проверка требований по ISO/IEC/IEEE 29148</div>
 <h1>{html.escape(title)}</h1>
 <div class="meta">{' &nbsp;·&nbsp; '.join(meta_parts)}</div>
</header>

<div class="verdict">{html.escape(verdict)}
 <small>Ниже — главное: что мешает запуску и что стоит уточнить у автора документа.</small>
</div>

<div class="stats">
 <div class="stat"><b>{requirements.group(1) if requirements else '—'}</b><span>Требований в документе</span></div>
 <div class="stat blocker"><b>{violations.group(1) if violations else '—'}</b><span>Замечаний всего</span></div>
 <div class="stat blocker"><b>{counts['blocker']}</b><span>Критичных (blocker)</span></div>
 <div class="stat major"><b>{counts['major']}</b><span>Важных (major)</span></div>
 <div class="stat minor"><b>{counts['minor']}</b><span>Мелких (minor)</span></div>
</div>

<div class="topgrid">
 <div class="panel"><h2>Что мешает запуску</h2>{finding_rows}</div>
 <div class="panel"><h2>Что стоит уточнить</h2>{fork_rows}</div>
</div>

<nav class="jump">{nav}</nav>

<div class="toolbar">
 <button class="active" data-filter="all">Все замечания</button>
 <button data-filter="blocker">Критичные</button>
 <button data-filter="major">Важные</button>
 <button data-filter="minor">Мелкие</button>
 <input id="q" placeholder="Найти в отчёте">
</div>

{section_cards(sections)}
</div>
<a class="up" href="#top">↑ Наверх</a>
<script>
let current='all';
const query=document.getElementById('q');
function apply() {{
 const q=query.value.toLowerCase().trim();
 document.querySelectorAll('.finding').forEach(el => {{
  const ok=(current==='all'||el.dataset.sev===current)&&el.textContent.toLowerCase().includes(q);
  el.style.display=ok?'':'none';
 }});
}}
document.querySelectorAll('[data-filter]').forEach(btn => btn.addEventListener('click', () => {{
 current=btn.dataset.filter;
 document.querySelectorAll('[data-filter]').forEach(b => b.classList.toggle('active', b===btn));
 apply();
}}));
query.addEventListener('input', apply);
</script>
</body>
</html>
"""
    target.write_text(page, encoding="utf-8")
    print(f"Готово: {target} ({target.stat().st_size} байт)")


if __name__ == "__main__":
    main()
