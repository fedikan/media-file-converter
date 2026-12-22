"""Workbook spec -> styled .xlsx (XlsxWriter): live formulas, native charts, links, dropdowns, conditional formats.

The caller (ropewalk-agents lib/documents/xlsx.ts) has already checked and calculated the formulas. Layout is fixed so
that formulas can be written without seeing the file: headers in row 1, data from row 2, totals right under the data.

{ author, accent: "2563EB", sheets: [{ name,
    columns: [{ header, format?, currency?, width?, options?, highlight? }],
    rows: [[cell]],            cell = scalar | null | { f: "=B2*C2", v: 10 } | { url, text }
    totals: [cell | null]?,    one per column
    charts: [{ type, title?, categories: 0, series: [1, 2] }]? }] }
"""
import datetime as dt
import io
import re

import xlsxwriter

FONT = 'Calibri'
INK, MUTED, LINE, BAND = '#1F2937', '#6B7280', '#E5E7EB', '#F8FAFC'
CHART_TYPES = {
    'column': ('column', None), 'bar': ('bar', None), 'line': ('line', None), 'area': ('area', None),
    'pie': ('pie', None), 'doughnut': ('doughnut', None),
    'stacked-column': ('column', 'stacked'), 'stacked-bar': ('bar', 'stacked'),
}
ISO_DATE = re.compile(r'^\d{4}-\d{2}-\d{2}$')
ISO_DATETIME = re.compile(r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}')


def mix(hex_color, share, other='FFFFFF'):
    """`share` of the colour, the rest of `other`."""
    a, b = (tuple(int(c.lstrip('#')[i:i + 2], 16) for i in (0, 2, 4)) for c in (hex_color, other))
    return '#%02X%02X%02X' % tuple(round(x * share + y * (1 - share)) for x, y in zip(a, b))


def number_format(col):
    fmt = col.get('format') or ''
    cents = '.00' if col.get('cents', True) else ''
    unit = str(col.get('currency') or '').replace('"', '')
    if fmt == 'money':
        if unit in ('$', '£', '€'):
            return f'"{unit}"#,##0{cents};[Red]-"{unit}"#,##0{cents}'
        tail = f' "{unit}"' if unit else ''
        return f'#,##0{cents}{tail};[Red]-#,##0{cents}{tail}'
    return {
        '': None, 'text': '@', 'integer': '#,##0', 'number': f'#,##0{cents}', 'percent': '0.0%',
        'date': 'dd.mm.yyyy', 'datetime': 'dd.mm.yyyy hh:mm', 'general': None,
    }.get(fmt, fmt)


def _has_cents(cells):
    """1,500 ₽ in a column of round amounts, 1,500.50 ₽ where some have kopecks."""
    values = [c.get('v') if isinstance(c, dict) else c for c in cells]
    return any(isinstance(v, float) and not isinstance(v, bool) and abs(v - round(v)) > 0.004 for v in values)


def _numeric(cells):
    values = [c.get('v') if isinstance(c, dict) and 'f' in c else c for c in cells if c is not None]
    return bool(values) and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values)


def _as_date(value, fmt):
    if isinstance(value, str) and fmt != 'text':
        try:
            if ISO_DATE.match(value):
                return dt.datetime.strptime(value, '%Y-%m-%d')
            if ISO_DATETIME.match(value):
                return dt.datetime.fromisoformat(value.replace('Z', '+00:00')).replace(tzinfo=None)
        except ValueError:
            return None
    return None


def _shown_length(cell, col):
    if cell is None:
        return 0
    if isinstance(cell, dict):
        cell = cell.get('text') or cell.get('v') or cell.get('url') or ''
    if isinstance(cell, bool):
        return 5
    if isinstance(cell, (int, float)):
        digits = len(f'{cell:,.2f}' if col.get('format') in ('money', 'number') and col.get('cents', True) else f'{cell:,.0f}' if float(cell).is_integer() else f'{cell:,.2f}')
        return digits + len(str(col.get('currency') or '')) + 1
    return max((len(line) for line in str(cell).split('\n')), default=0)


def _width(col, cells):
    if col.get('width'):
        longest = max((_shown_length(c, col) for c in cells), default=0)
        return max(6, min(80, max(float(col['width']), min(46, longest / 3))))  # at most about three lines
    header = max((len(w) for w in str(col['header']).split()), default=0) + 4  # the filter button
    body = max((_shown_length(c, col) for c in cells), default=0) + 3
    return max(9, min(46, max(header, body)))


class Formats:
    def __init__(self, book):
        self.book, self.made = book, {}

    def get(self, **props):
        key = tuple(sorted(props.items()))
        if key not in self.made:
            self.made[key] = self.book.add_format({'font_name': FONT, 'font_size': 11, 'font_color': INK, 'valign': 'vcenter', **props})
        return self.made[key]


def _write(ws, row, c, cell, col, formats, **style):
    fmt = number_format(col)
    props = dict(style)
    if fmt:
        props['num_format'] = fmt
    value = cell
    if isinstance(cell, dict) and 'url' in cell:
        props.pop('num_format', None)
        link = formats.get(**{**props, 'font_color': '#2563EB', 'underline': 1})
        url, text = str(cell['url']), str(cell.get('text') or cell['url'])
        if len(url) <= 2000 and ws.write_url(row, c, url, link, text[:255]) == 0:
            return
        value = text
    if isinstance(cell, dict) and 'f' in cell:
        cached = cell.get('v')
        ws.write_formula(row, c, cell['f'], formats.get(**props), cached if cached is not None else 0)
        return
    date = _as_date(value, col.get('format'))
    if date is not None:
        props['num_format'] = fmt if fmt and re.search('[dmyhs]', fmt) else 'dd.mm.yyyy hh:mm' if date.time() != dt.time() else 'dd.mm.yyyy'
        ws.write_datetime(row, c, date, formats.get(**{**props, 'align': 'left'}))
    elif value is None or value == '':
        ws.write_blank(row, c, None, formats.get(**props))
    elif isinstance(value, bool):
        ws.write_boolean(row, c, value, formats.get(**props))
    elif isinstance(value, (int, float)):
        ws.write_number(row, c, value, formats.get(**props))
    else:
        ws.write_string(row, c, str(value)[:32000], formats.get(**{**props, 'text_wrap': True, 'indent': 1}))


def _chart(book, sheet_name, spec, columns, count, palette):
    kind, subtype = CHART_TYPES.get(spec.get('type'), CHART_TYPES['column'])
    chart = book.add_chart({'type': kind, **({'subtype': subtype} if subtype else {})})
    round_chart = kind in ('pie', 'doughnut')
    series = spec['series'][:1] if round_chart else spec['series']
    label = {'name': FONT, 'size': 10, 'color': MUTED}
    for i, s in enumerate(series):
        color = palette[i % len(palette)]
        entry = {
            'name': [sheet_name, 0, s], 'categories': [sheet_name, 1, spec['categories'], count, spec['categories']],
            'values': [sheet_name, 1, s, count, s],
        }
        if round_chart:
            entry['points'] = [{'fill': {'color': palette[k % len(palette)]}, 'border': {'color': '#FFFFFF', 'width': 1.5}} for k in range(count)]
            entry['data_labels'] = {'percentage': True, 'font': {'name': FONT, 'size': 10, 'color': '#FFFFFF' if kind == 'pie' else INK}}
        elif kind == 'line':
            entry.update(line={'color': color, 'width': 2.5}, marker={'type': 'circle', 'size': 6, 'fill': {'color': color}, 'border': {'color': '#FFFFFF'}} if count <= 24 else {'type': 'none'})
        else:
            entry.update(fill={'color': color}, border={'none': True}, gap=60)
            if (kind == 'bar' or count <= 8) and not subtype and len(series) == 1:
                entry['data_labels'] = {'value': True, 'num_format': '0%' if columns[s].get('format') == 'percent' else '#,##0', 'font': label}
        chart.add_series(entry)
    title = spec.get('title') or (columns[series[0]]['header'] if len(series) == 1 else '')
    chart.set_title({'name': title, 'overlay': False, 'name_font': {'name': FONT, 'size': 14, 'bold': True, 'color': INK}} if title else {'none': True})
    if kind == 'bar':
        # XlsxWriter swaps the axes of a bar chart: y holds the names. Reversed, they follow the table from the top;
        # the numbers stand at the bars instead of an axis that would jump to the upper edge.
        chart.set_y_axis({'num_font': label, 'line': {'none': True}, 'major_tick_mark': 'none', 'major_gridlines': {'visible': False}, 'reverse': True})
        chart.set_x_axis({'visible': False, 'major_gridlines': {'visible': False}, 'num_format': '#,##0'})
    elif not round_chart:
        grid = {'visible': True, 'line': {'color': LINE, 'width': 0.75}}
        plain = {'num_font': label, 'line': {'none': True}, 'major_tick_mark': 'none'}
        chart.set_x_axis({**plain, 'major_gridlines': {'visible': False}, **({'interval_unit': -(-count // 12)} if count > 14 else {})})
        chart.set_y_axis({**plain, 'major_gridlines': grid, 'num_format': '0%' if columns[series[0]].get('format') == 'percent' else '#,##0'})
    chart.set_legend({'none': True} if len(series) == 1 and not round_chart else {'position': 'bottom', 'font': label})
    chart.set_chartarea({'border': {'color': LINE}, 'fill': {'color': '#FFFFFF'}})
    height = 340 if kind != 'bar' else max(340, min(700, 90 + 28 * count))
    chart.set_size({'width': 620, 'height': height})
    return chart, height


def build(spec):
    out = io.BytesIO()
    book = xlsxwriter.Workbook(out, {
        'in_memory': True, 'strings_to_formulas': False, 'strings_to_urls': False, 'strings_to_numbers': False,
        'use_future_functions': True, 'nan_inf_to_errors': True,
    })
    book.set_properties({'author': str(spec.get('author') or 'Ropewalk'), 'title': str(spec.get('title') or '')})
    book.set_calc_mode('auto')
    formats = Formats(book)
    accent = '#' + str(spec.get('accent') or '2563EB').lstrip('#').upper()
    palette = [accent, '#F59E0B', '#10B981', '#8B5CF6', '#EF4444', '#0EA5E9', '#EC4899', '#84CC16', '#64748B', '#14B8A6']
    header = formats.get(bold=True, font_color='#FFFFFF', bg_color=accent, text_wrap=True, border=1, border_color=mix(accent, .8, '000000'), indent=1)

    header_right = formats.get(bold=True, font_color='#FFFFFF', bg_color=accent, text_wrap=True, border=1, border_color=mix(accent, .8, '000000'), align='right')

    # All sheets first: formulas and charts may point at a later one.
    sheets = [(book.add_worksheet(s['name']), s) for s in spec['sheets']]
    for ws, s in sheets:
        rows = s['rows']
        columns = [{**col, 'cents': _has_cents([r[c] for r in rows]), 'numeric': _numeric([r[c] for r in rows])} for c, col in enumerate(s['columns'])]
        n, width = len(rows), len(columns)
        widths = [_width(col, [r[c] for r in rows[:2000]] + [(s.get('totals') or [None] * width)[c]]) for c, col in enumerate(columns)]
        ws.hide_gridlines(2)
        ws.set_tab_color(accent)
        ws.set_row(0, 34 if any(len(str(c['header'])) > widths[i] for i, c in enumerate(columns)) else 26)
        for c, col in enumerate(columns):
            ws.set_column(c, c, widths[c])
            ws.write_string(0, c, str(col['header']), header_right if col['numeric'] else header)
        for r, row in enumerate(rows, 1):
            band = {'bg_color': BAND} if r % 2 == 0 else {}
            for c, col in enumerate(columns):
                own = (s.get('rowFormats') or [None] * n)[r - 1]
                value = row[c].get('v') if isinstance(row[c], dict) and 'f' in row[c] else row[c]
                if own and (isinstance(row[c], dict) or isinstance(value, (int, float))):
                    col = {**col, **own, 'cents': _has_cents([row[c]])}
                _write(ws, r, c, row[c], col, formats, bottom=1, bottom_color=LINE, **band)
        if s.get('totals') and n:
            for c, col in enumerate(columns):
                _write(ws, n + 1, c, s['totals'][c], col, formats, bold=True, top=2, top_color=accent, bg_color=mix(accent, .1))
            ws.set_row(n + 1, 22)

        ws.freeze_panes(1, 1 if width > 7 else 0)
        if n:
            ws.autofilter(0, 0, n, width - 1)
        for c, col in enumerate(columns):
            if not n:
                break
            if col.get('options'):
                options = [str(o)[:80] for o in col['options']]
                if len(','.join(options)) <= 250:
                    ws.data_validation(1, c, n + 200, c, {'validate': 'list', 'source': options, 'error_type': 'warning'})
            look = col.get('highlight')
            if look == 'bars':
                ws.conditional_format(1, c, n, c, {'type': 'data_bar', 'bar_color': mix(accent, .45), 'bar_solid': True, 'min_type': 'num', 'min_value': 0})
            elif look == 'scale':
                ws.conditional_format(1, c, n, c, {'type': '3_color_scale', 'min_color': '#F8B4B4', 'mid_color': '#FDE68A', 'max_color': '#A7E3B5'})
            elif look == 'scale-low-is-good':
                ws.conditional_format(1, c, n, c, {'type': '3_color_scale', 'min_color': '#A7E3B5', 'mid_color': '#FDE68A', 'max_color': '#F8B4B4'})
            elif look == 'negative-red':
                ws.conditional_format(1, c, n, c, {'type': 'cell', 'criteria': '<', 'value': 0, 'format': book.add_format({'font_color': '#DC2626', 'bg_color': '#FEE2E2'})})

        charts = [c for c in (s.get('charts') or []) if n and c.get('series')]
        beside = sum(widths) < 110
        x, y = (width + 1, 1) if beside else (0, n + 4)
        for spec_chart in charts:
            chart, height = _chart(book, s['name'], spec_chart, columns, n, palette)
            ws.insert_chart(y, x, chart, {'object_position': 3})
            y += height // 20 + 2

        ws.set_landscape() if sum(widths) > 90 or charts else ws.set_portrait()
        ws.set_paper(9)
        ws.fit_to_pages(1, 0)
        ws.repeat_rows(0)
        ws.set_margins(left=.4, right=.4, top=.5, bottom=.6)
        ws.set_footer('&C&9&P / &N')
    book.close()
    return out.getvalue()
