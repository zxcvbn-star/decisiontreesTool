import html
import math

import plotly.graph_objects as go

NODE_W = 170
NODE_H = 58
LEAF_W = 130
LEAF_H = 70
ROW = 128
GAP_X = 18
MARGIN = 16
LABEL_OFFSET = 17
ELLIPSE_POINTS = 72
MAX_TITLE = 18

INTERNAL = {'face': '#301d00', 'edge': '#e0b04a', 'text': '#f3e6c8', 'width': 2}
LEAF = {'face': '#2e1822', 'edge': '#e494ba', 'text': '#f8dde9', 'width': 2}
EDGE_COLOR = '#6b5a43'
LABEL_COLOR = '#444444'

CONFIG = {
    'scrollZoom': True,
    'displaylogo': False,
    'responsive': True,
    'doubleClick': 'reset',
    'showSendToCloud': False,
    'modeBarButtonsToRemove': ['select2d', 'lasso2d'],
}


def esc(text):
    return html.escape(str(text), quote=False)


def shorten(text):
    if len(text) > MAX_TITLE:
        return text[:MAX_TITLE - 2] + '..'
    return text


def format_text(title, lines):
    parts = ['<b>' + esc(title) + '</b>']
    for line in lines:
        parts.append(esc(line))
    return '<br>'.join(parts)


def place(nodes, node_id, depth, state, positions):
    node = nodes[node_id]
    if len(node['children']) == 0:
        x = MARGIN + state['slot'] * (NODE_W + GAP_X) + NODE_W / 2.0
        state['slot'] = state['slot'] + 1
    else:
        centers = []
        for child in node['children']:
            place(nodes, child['target'], depth + 1, state, positions)
            centers.append(positions[child['target']]['x'])
        x = (centers[0] + centers[len(centers) - 1]) / 2.0
    positions[node_id] = {'x': x, 'depth': depth}
    if depth > state['depth']:
        state['depth'] = depth


def center_y(depth, height):
    half = max(NODE_H, LEAF_H) / 2.0
    return height - MARGIN - half - depth * ROW


def half_height(node):
    if len(node['children']) == 0:
        return LEAF_H / 2.0
    return NODE_H / 2.0


def rectangle_points(cx, cy):
    x0 = cx - NODE_W / 2.0
    x1 = cx + NODE_W / 2.0
    y0 = cy - NODE_H / 2.0
    y1 = cy + NODE_H / 2.0
    return [x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0]


def ellipse_points(cx, cy):
    xs = []
    ys = []
    radius_x = LEAF_W / 2.0
    radius_y = LEAF_H / 2.0

    for index in range(ELLIPSE_POINTS + 1):
        angle = 2 * math.pi * index / ELLIPSE_POINTS
        xs.append(cx + radius_x * math.cos(angle))
        ys.append(cy + radius_y * math.sin(angle))

    return xs, ys


def label_position(start_x, start_y, end_x, end_y, is_left):
    dx = end_x - start_x
    dy = end_y - start_y
    length = math.hypot(dx, dy)
    normal_x = -dy / length
    normal_y = dx / length
    if is_left and normal_x > 0:
        normal_x = -normal_x
        normal_y = -normal_y
    if not is_left and normal_x < 0:
        normal_x = -normal_x
        normal_y = -normal_y
    middle_x = (start_x + end_x) / 2.0
    middle_y = (start_y + end_y) / 2.0

    return middle_x + normal_x * LABEL_OFFSET, middle_y + normal_y * LABEL_OFFSET


def build_figure(nodes, positions, width, height):
    figure = go.Figure()
    edge_x = []
    edge_y = []
    edge_labels = []

    for node_id in nodes:
        node = nodes[node_id]

        if len(node['children']) == 0:
            continue

        start_x = positions[node_id]['x']
        start_y = center_y(positions[node_id]['depth'], height) - half_height(node)

        for child in node['children']:
            target = child['target']

            end_x = positions[target]['x']
            end_y = center_y(positions[target]['depth'], height) + half_height(nodes[target])

            edge_x.extend([start_x, end_x, None])
            edge_y.extend([start_y, end_y, None])

            label_x, label_y = label_position(start_x, start_y, end_x, end_y, end_x < start_x)

            edge_labels.append({'x': label_x, 'y': label_y, 'text': child['label']})

    figure.add_trace(go.Scatter(
        x=edge_x,
        y=edge_y,
        mode='lines',
        line={
            'color': EDGE_COLOR,
            'width': 2
        },
        hoverinfo='skip',
        showlegend=False,
    ))

    for node_id in nodes:
        node = nodes[node_id]

        cx = positions[node_id]['x']
        cy = center_y(positions[node_id]['depth'], height)

        if node['leaf']:
            style = LEAF
            xs, ys = ellipse_points(cx, cy)
        else:
            style = INTERNAL
            xs, ys = rectangle_points(cx, cy)

        figure.add_trace(go.Scatter(
            x=xs,
            y=ys,
            mode='lines',
            fill='toself',
            fillcolor=style['face'],
            line={
                'color': style['edge'],
                'width': style['width']
            },
            hoveron='fills',
            text=format_text(node['hover_title'], node['hover_lines']),
            hoverinfo='text',
            showlegend=False,
        ))
        background = None
        if not node['leaf']:
            background = style['face']

        figure.add_annotation(
            x=cx,
            y=cy,
            text=format_text(shorten(node['title']), node['lines']),
            showarrow=False,
            bgcolor=background,
            borderpad=1,
            font={
                'size': 11,
                'color': style['text']
            },
        )

    for label in edge_labels:
        figure.add_annotation(
            x=label['x'],
            y=label['y'],
            text=label['text'],
            showarrow=False,
            font={
                'size': 12,
                'color': LABEL_COLOR
            },
        )

    figure.add_trace(go.Scatter(
        x=[None],
        y=[None],
        mode='markers',
        name='Węzeł decyzyjny',
        marker={
            'symbol': 'square',
            'size': 14,
            'color': INTERNAL['face'],
            'line': {
                'color': INTERNAL['edge'],
                'width': 2
            }
        },
    ))

    figure.add_trace(go.Scatter(
        x=[None],
        y=[None],
        mode='markers',
        name='Liść',
        marker={
            'symbol': 'circle',
            'size': 14,
            'color': LEAF['face'],
            'line': {
                'color': LEAF['edge'],
                'width': 2
            }
        },
    ))

    figure.add_trace(go.Scatter(
        x=[None],
        y=[None],
        mode='markers',
        name='Krawędzie',
        marker={
            'symbol': 'line-nw-open',
            'size': 14,
            'color': '#111111'
        },
    ))

    figure.update_layout(
        autosize=True,
        margin={'l': 0, 'r': 0, 't': 36, 'b': 0},
        paper_bgcolor='white',
        plot_bgcolor='white',
        showlegend=True,
        legend={
            'orientation': 'h',
            'x': 0,
            'y': 1,
            'xanchor': 'left',
            'yanchor': 'bottom',
            'bgcolor': 'rgba(255,255,255,0.92)',
            'bordercolor': '#d9d9d9',
            'borderwidth': 1,
            'itemclick': False,
            'itemdoubleclick': False,
            'font': {
                'size': 12
            },
        },
        hovermode='closest',
        dragmode='pan',
        hoverlabel={
            'align': 'left',
            'font':
                {
                    'size': 13
                }
        },
        xaxis={
            'visible': False,
            'range': [0, width]
        },
        yaxis={
            'visible': False,
            'range': [0, height],
            'scaleanchor': 'x',
            'scaleratio': 1
        },
    )

    return figure


def build_tree_html(nodes, div_id='drzewo', include_js=True):
    state = {'slot': 0, 'depth': 0}
    positions = {}
    place(nodes, 0, 0, state, positions)

    levels = state['depth'] + 1
    width = state['slot'] * (NODE_W + GAP_X) - GAP_X + 2 * MARGIN
    height = (levels - 1) * ROW + max(NODE_H, LEAF_H) + 2 * MARGIN
    figure = build_figure(nodes, positions, width, height)

    return figure.to_html(
        full_html=False,
        include_plotlyjs=include_js,
        config=CONFIG,
        default_width='100%',
        default_height='100%',
        div_id=div_id,
    )


def outline_node(nodes, node_id, label=''):
    node = nodes[node_id]
    head = node['title'] + ' ' + ' '.join(node['lines'])
    if label:
        head = label + ': ' + head
    if len(node['children']) == 0:
        return '<li>' + esc(head) + '</li>'
    inner = ''
    for child in node['children']:
        inner = inner + outline_node(nodes, child['target'], child['label'])
    return '<li>' + esc(head) + '<ul>' + inner + '</ul></li>'


def build_outline(nodes):
    return '<ul>' + outline_node(nodes, 0) + '</ul>'
