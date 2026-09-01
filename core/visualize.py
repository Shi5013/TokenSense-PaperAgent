from __future__ import annotations

import argparse
import html
import json
from collections import Counter
from pathlib import Path
from typing import Any


_GRAPH_SCRIPT = r"""
(() => {
  const graph = __GRAPH_DATA__;
  const svg = document.getElementById('paperRelationshipGraph');
  const controls = [...document.querySelectorAll('[data-graph-edge]')];
  const ns = 'http://www.w3.org/2000/svg';
  const palette = {
    Query: '#18212f', Paper: '#405cf5', Author: '#18a999', Venue: '#f59e42'
  };
  const edgeStyle = {
    MATCHES: ['#c4cad7', '1', ''], CITES: ['#20a36a', '2', ''],
    SIMILAR_TO: ['#8b5cf6', '1.5', '5 4'], AUTHOR_OF: ['#18a999', '1', '3 4'],
    PUBLISHED_IN: ['#f59e42', '1', '3 4']
  };
  function element(name, attrs = {}) {
    const value = document.createElementNS(ns, name);
    Object.entries(attrs).forEach(([key, item]) => value.setAttribute(key, String(item)));
    return value;
  }
  function selectedTypes() {
    return new Set(controls.filter(item => item.checked).map(item => item.dataset.graphEdge));
  }
  function placeRing(items, radius, centerX, centerY, offset = -Math.PI / 2) {
    const positions = new Map();
    items.forEach((node, index) => {
      const angle = offset + (2 * Math.PI * index / Math.max(1, items.length));
      positions.set(node.id, {x: centerX + radius * Math.cos(angle), y: centerY + radius * Math.sin(angle)});
    });
    return positions;
  }
  function render() {
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    const types = selectedTypes();
    const edges = graph.edges.filter(edge => types.has(edge.type));
    const incident = new Set(edges.flatMap(edge => [edge.source, edge.target]));
    const nodes = graph.nodes.filter(node => incident.has(node.id));
    const byId = new Map(nodes.map(node => [node.id, node]));
    const results = nodes.filter(node => node.type === 'Paper' && node.is_result !== false)
      .sort((a, b) => (a.rank || 999) - (b.rank || 999));
    const neighbors = nodes.filter(node => node.type === 'Paper' && node.is_result === false);
    const auxiliary = nodes.filter(node => !['Paper', 'Query'].includes(node.type));
    const queries = nodes.filter(node => node.type === 'Query');
    const positions = new Map();
    queries.forEach(node => positions.set(node.id, {x: 500, y: 370}));
    placeRing(results, 220, 500, 370).forEach((value, key) => positions.set(key, value));
    placeRing(neighbors, 315, 500, 370, -Math.PI / 2 + 0.08).forEach((value, key) => positions.set(key, value));
    placeRing(auxiliary, 350, 500, 370, -Math.PI / 2 + 0.16).forEach((value, key) => positions.set(key, value));
    const defs = element('defs');
    const marker = element('marker', {id: 'citationArrow', markerWidth: 7, markerHeight: 7, refX: 7, refY: 3.5, orient: 'auto'});
    marker.appendChild(element('path', {d: 'M0,0 L7,3.5 L0,7 z', fill: '#20a36a'}));
    defs.appendChild(marker); svg.appendChild(defs);
    edges.forEach(edge => {
      const source = positions.get(edge.source), target = positions.get(edge.target);
      if (!source || !target) return;
      const style = edgeStyle[edge.type] || ['#ccd2df', '1', ''];
      const line = element('line', {x1: source.x, y1: source.y, x2: target.x, y2: target.y,
        stroke: style[0], 'stroke-width': style[1], 'stroke-dasharray': style[2], opacity: edge.type === 'MATCHES' ? 0.45 : 0.8});
      if (edge.type === 'CITES') line.setAttribute('marker-end', 'url(#citationArrow)');
      const title = element('title');
      title.textContent = `${edge.type} | ${edge.provenance || 'unknown'} | score=${edge.score ?? edge.confidence ?? ''}`;
      line.appendChild(title); svg.appendChild(line);
    });
    nodes.forEach(node => {
      const point = positions.get(node.id); if (!point) return;
      const group = element('g');
      const radius = node.type === 'Query' ? 28 : node.type === 'Paper' ? (node.is_result === false ? 7 : 11) : 8;
      const fill = node.type === 'Paper' && node.is_result === false ? '#aeb8ef' : (palette[node.type] || '#7b8799');
      group.appendChild(element('circle', {cx: point.x, cy: point.y, r: radius, fill, stroke: '#fff', 'stroke-width': 1.5}));
      const label = element('text', {x: point.x, y: point.y + 3.5, 'text-anchor': 'middle', fill: '#fff', 'font-size': 9});
      label.textContent = node.type === 'Query' ? 'Q' : node.type === 'Paper' ? (node.rank || '·') : node.type[0];
      group.appendChild(label);
      const title = element('title');
      title.textContent = `${node.type}: ${node.label || node.id}${node.year ? ` (${node.year})` : ''}`;
      group.appendChild(title); svg.appendChild(group);
    });
    const note = element('text', {x: 18, y: 738, fill: '#657084', 'font-size': 12});
    note.textContent = `显示 ${nodes.length} 个节点 / ${edges.length} 条边；绿色箭头=CITES，紫色虚线=SIMILAR_TO。`;
    svg.appendChild(note);
  }
  controls.forEach(item => item.addEventListener('change', render));
  render();
})();
"""


def render_visualization(json_path: Path, output_path: Path) -> None:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    results = payload.get("results", [])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(_html_document(payload, results), encoding="utf-8")


def _html_document(payload: dict[str, Any], results: list[dict[str, Any]]) -> str:
    task = payload.get("task") or {}
    summary = payload.get("retrieval_summary") or {}
    usage = payload.get("token_usage") or {}
    final_scoring = (payload.get("execution") or {}).get("final_scoring") or {}
    sources = Counter(
        source
        for result in results
        for source in str(result.get("source") or "unknown").split("+")
    )
    bars = _score_bars(results)
    relationship_graph = _relationship_graph(payload)
    token_table = _token_usage_table(usage)
    rows = "".join(_table_row(result) for result in results)
    source_text = ", ".join(f"{name}: {count}" for name, count in sources.most_common()) or "n/a"
    warnings = payload.get("warnings") or []
    warning_html = "".join(f"<li>{html.escape(str(item))}</li>" for item in warnings)
    effective_weights_text = html.escape(
        json.dumps(final_scoring.get("effective_weights") or {}, ensure_ascii=False)
    )
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Weighted Final Top-30 Visualization</title>
<style>
:root{{--bg:#f6f8fb;--card:#fff;--ink:#18212f;--muted:#657084;--accent:#405cf5;--line:#e2e7f0}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,sans-serif}}
main{{max-width:1200px;margin:32px auto;padding:0 20px}}h1{{font-size:27px;margin-bottom:4px}}.query{{color:var(--muted);margin-top:0}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:22px 0}}.card,.panel{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px}}
.value{{font-size:25px;font-weight:700}}.label{{color:var(--muted)}}.panel{{margin:14px 0;overflow:auto}}svg{{min-width:920px;width:100%;height:auto}}
table{{border-collapse:collapse;width:100%;min-width:900px}}th,td{{padding:9px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}th{{position:sticky;top:0;background:#fff}}a{{color:var(--accent);text-decoration:none}}
.score{{font-variant-numeric:tabular-nums;font-weight:700}}.muted{{color:var(--muted)}}
.graph-controls{{display:flex;flex-wrap:wrap;gap:12px;margin:8px 0 12px}}.graph-controls label{{white-space:nowrap}}
@media(max-width:760px){{.cards{{grid-template-columns:repeat(2,1fr)}}}}
</style></head><body><main>
<h1>Weighted Final Top-30</h1><p class="query">{html.escape(str(task.get('original_query') or ''))}</p>
<section class="cards">
<div class="card"><div class="value">{len(results)}</div><div class="label">输出论文</div></div>
<div class="card"><div class="value">{summary.get('deduped_candidates', 0)}</div><div class="label">去重候选</div></div>
<div class="card"><div class="value">{usage.get('total_tokens', 0)}</div><div class="label">直接统计 Token</div></div>
<div class="card"><div class="value">{((usage.get('by_execution_backend') or {}).get('closed_api') or {}).get('total_tokens', usage.get('total_tokens', 0))}</div><div class="label">闭源 API Token</div></div>
<div class="card"><div class="value">{((usage.get('by_execution_backend') or {}).get('local_model') or {}).get('total_tokens', 0)}</div><div class="label">本地模型 Token</div></div>
<div class="card"><div class="value">{summary.get('elapsed_seconds', 0)}s</div><div class="label">端到端耗时</div></div>
</section>
<section class="panel"><h2>分阶段模型消耗</h2>{token_table}</section>
<section class="panel"><h2>最终评分公式</h2><p><code>{html.escape(str(final_scoring.get('formula') or ''))}</code></p>
<p class="muted">实际权重：{effective_weights_text}；venue 覆盖率：{float(final_scoring.get('venue_coverage') or 0):.1%}；venue 项：{'启用' if final_scoring.get('venue_enabled') else '覆盖不足，禁用并重归一化'}。</p></section>
<section class="panel"><h2>最终得分与 Reranker 相关性</h2><p class="muted">蓝色为最终得分，橙色为原始 Reranker 相关性。</p>{bars}</section>
<section class="panel"><h2>多关系论文图谱</h2>{relationship_graph}</section>
<section class="panel"><h2>来源覆盖</h2><p>{html.escape(source_text)}</p></section>
<section class="panel"><h2>论文明细</h2><table><thead><tr><th>#</th><th>最终</th><th>相关性 R</th><th>时间 T</th><th>引用 C</th><th>Venue V</th><th>年份</th><th>引用数</th><th>标题</th><th>Venue / 等级</th><th>来源</th></tr></thead><tbody>{rows}</tbody></table></section>
<section class="panel"><h2>Warnings</h2><ul>{warning_html or '<li>None</li>'}</ul></section>
</main></body></html>"""


def _score_bars(results: list[dict[str, Any]]) -> str:
    width = 980
    left = 390
    plot_width = 540
    row_height = 28
    height = max(80, 45 + row_height * len(results))
    elements = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Final and reranker scores">']
    for index, result in enumerate(results):
        y = 28 + index * row_height
        final_score = _score(result.get("final_score"))
        reranker_score = _score(result.get("reranker_score"))
        title = str(result.get("title") or "")
        short_title = title if len(title) <= 52 else title[:49] + "…"
        elements.append(
            f'<text x="4" y="{y + 14}" font-size="12">{html.escape(str(result.get("rank", index + 1)))}. {html.escape(short_title)}</text>'
        )
        elements.append(f'<rect x="{left}" y="{y}" width="{plot_width}" height="18" rx="4" fill="#edf0f7"/>')
        elements.append(
            f'<rect x="{left}" y="{y}" width="{final_score * plot_width:.1f}" height="9" rx="3" fill="#405cf5"/>'
        )
        elements.append(
            f'<rect x="{left}" y="{y + 9}" width="{reranker_score * plot_width:.1f}" height="9" rx="3" fill="#f59e42"/>'
        )
        elements.append(f'<text x="{left + plot_width + 8}" y="{y + 14}" font-size="12">F {final_score:.4f} / R {reranker_score:.4f}</text>')
    elements.append("</svg>")
    return "".join(elements)


def _relationship_graph(payload: dict[str, Any]) -> str:
    graph = payload.get("graph") or {}
    nodes = [node for node in graph.get("nodes", []) if isinstance(node, dict)]
    edges = [edge for edge in graph.get("edges", []) if isinstance(edge, dict)]
    if not nodes or not edges:
        return '<p class="muted">没有可显示的关系。</p>'
    safe_graph = json.dumps(
        {"nodes": nodes, "edges": edges, "summary": graph.get("summary") or {}},
        ensure_ascii=False,
    ).replace("</", "<\\/")
    controls = "".join(
        f'<label><input type="checkbox" data-graph-edge="{kind}" {"checked" if checked else ""}> {label}</label>'
        for kind, label, checked in (
            ("CITES", "引用", True),
            ("SIMILAR_TO", "相似", True),
            ("MATCHES", "Query 匹配", False),
            ("PUBLISHED_IN", "Venue", False),
            ("AUTHOR_OF", "作者", False),
        )
    )
    script = _GRAPH_SCRIPT.replace("__GRAPH_DATA__", safe_graph)
    summary = graph.get("summary") or {}
    summary_text = html.escape(json.dumps(summary.get("edge_types") or {}, ensure_ascii=False))
    return (
        f'<div class="graph-controls">{controls}</div>'
        f'<p class="muted">边统计：{summary_text}。默认突出论文间引用和算法相似关系；悬停查看来源。</p>'
        '<svg id="paperRelationshipGraph" viewBox="0 0 1000 760" role="img" aria-label="Interactive scholarly relationship graph"></svg>'
        f"<script>{script}</script>"
    )


def _token_usage_table(usage: dict[str, Any]) -> str:
    records = usage.get("by_stage") or []
    if not records:
        return '<p class="muted">本次运行没有模型 Token 记录。</p>'
    rows = []
    for item in records:
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(item.get('stage') or ''))}</td>"
            f"<td>{html.escape(str(item.get('execution_backend') or 'closed_api'))}</td>"
            f"<td>{html.escape(str(item.get('provider') or ''))}</td>"
            f"<td>{html.escape(str(item.get('model') or ''))}</td>"
            f"<td>{int(item.get('calls') or 0)}</td>"
            f"<td>{int(item.get('input_tokens') or 0)}</td>"
            f"<td>{int(item.get('output_tokens') or 0)}</td>"
            f"<td class=\"score\">{int(item.get('total_tokens') or 0)}</td>"
            "</tr>"
        )
    return (
        '<table><thead><tr><th>阶段</th><th>执行后端</th><th>服务商</th><th>模型</th>'
        '<th>调用</th><th>输入</th><th>输出</th><th>总 Token</th></tr></thead><tbody>'
        + "".join(rows)
        + "</tbody></table>"
        + f'<p class="muted">搜索 API 调用：{int(usage.get("search_api_calls") or 0)}；搜索 API 调用不计作模型 Token。</p>'
    )


def _table_row(result: dict[str, Any]) -> str:
    title = html.escape(str(result.get("title") or ""))
    url = str(result.get("url") or "")
    title_cell = f'<a href="{html.escape(url, quote=True)}">{title}</a>' if url else title
    breakdown = result.get("score_breakdown") or {}
    venue_rank = result.get("venue_rank") or {}
    venue_level = ""
    if venue_rank.get("scheme") and venue_rank.get("tier"):
        venue_level = f"{venue_rank['scheme']} {venue_rank['tier']}"
    elif venue_rank.get("imputed"):
        venue_level = "imputed"
    venue_score = breakdown.get("venue_score")
    venue_mapped_score = breakdown.get("venue_mapped_score")
    venue_score_cell = _optional_score(venue_score)
    if venue_score is None and venue_mapped_score is not None:
        venue_score_cell = (
            f"{_score(venue_mapped_score):.4f}<br>"
            '<span class="muted">已识别，未计入</span>'
        )
    return "".join(
        [
            "<tr>",
            f"<td>{result.get('rank', '')}</td>",
            f"<td class=\"score\">{_score(result.get('final_score')):.4f}</td>",
            f"<td>{_score(breakdown.get('relevance_score')):.4f}</td>",
            f"<td>{_score(breakdown.get('recency_score')):.4f}</td>",
            f"<td>{_score(breakdown.get('citation_impact_score')):.4f}</td>",
            f"<td>{venue_score_cell}</td>",
            f"<td>{result.get('year') or ''}</td>",
            f"<td>{result.get('citation_count') or 0}</td>",
            f"<td>{title_cell}</td>",
            f"<td>{html.escape(str(result.get('venue') or ''))}<br><span class=\"muted\">{html.escape(venue_level)}</span></td>",
            f"<td class=\"muted\">{html.escape(str(result.get('source') or ''))}</td>",
            "</tr>",
        ]
    )


def _score(value: object) -> float:
    try:
        return min(1.0, max(0.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _optional_score(value: object) -> str:
    return "—" if value is None else f"{_score(value):.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize reranker_top30.json as HTML.")
    parser.add_argument("json_path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.json_path.with_suffix(".html")
    render_visualization(args.json_path, output)
    print(f"Wrote visualization to {output}")


if __name__ == "__main__":
    main()
