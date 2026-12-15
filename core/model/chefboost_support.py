import ast
import contextlib
import importlib
import math
import os
import shutil
import sys
import tempfile
import threading

import numpy as np
import pandas as pd
from chefboost import Chefboost as chef

from .model import BaseTreeModel

FIT_LOCK = threading.Lock()
OPERATORS = {
    ast.LtE: '<=',
    ast.Lt: '<',
    ast.Gt: '>',
    ast.GtE: '>=',
    ast.Eq: '==',
    ast.NotEq: '!=',
}
OPERATOR_ORDER = {'<=': 0, '<': 0, '==': 1, '!=': 2, '>': 3, '>=': 3}


@contextlib.contextmanager
def object_strings():
    previous = None
    try:
        previous = pd.get_option('future.infer_string')
        pd.set_option('future.infer_string', False)
    except Exception:
        previous = None
    try:
        yield
    finally:
        if previous is not None:
            pd.set_option('future.infer_string', previous)


def purge_outputs_modules():
    for name in list(sys.modules):
        if name == 'outputs' or name.startswith('outputs.'):
            del sys.modules[name]


def train_rules(X, labels, feature_names, algorithm, max_depth):
    with FIT_LOCK:
        workdir = tempfile.mkdtemp(prefix='chefboost_')
        previous_dir = os.getcwd()
        previous_path = list(sys.path)
        previous_bytecode = sys.dont_write_bytecode
        try:
            os.chdir(workdir)
            sys.path.insert(0, workdir)
            sys.dont_write_bytecode = True
            purge_outputs_modules()
            importlib.invalidate_caches()
            with object_strings():
                frame = pd.DataFrame(X, columns=list(feature_names))
                frame['Decision'] = pd.Series(list(labels), dtype=object)
                config = {'algorithm': algorithm, 'enableParallelism': False, 'max_depth': int(max_depth)}
                chef.fit(frame, config, silent=True)
            rules_path = os.path.join(workdir, 'outputs', 'rules', 'rules.py')
            with open(rules_path, encoding='utf-8') as handle:
                return handle.read()
        finally:
            os.chdir(previous_dir)
            sys.path[:] = previous_path
            sys.dont_write_bytecode = previous_bytecode
            purge_outputs_modules()
            shutil.rmtree(workdir, ignore_errors=True)


def read_meta(lines, lineno):
    index = lineno - 2
    if index >= 0:
        text = lines[index].strip()
        if text.startswith('# {'):
            try:
                import json
                return json.loads(text[2:])
            except ValueError:
                return {}
    return {}


def parse_condition(test):
    if not isinstance(test, ast.Compare) or len(test.ops) != 1:
        raise ValueError('Nieobslugiwany warunek w regulach Chefboost')
    left = test.left
    if not (isinstance(left, ast.Subscript) and isinstance(left.value, ast.Name) and left.value.id == 'obj'):
        raise ValueError('Nieobslugiwany warunek w regulach Chefboost')
    index = int(ast.literal_eval(left.slice))
    operator = OPERATORS[type(test.ops[0])]
    value = ast.literal_eval(test.comparators[0])
    return index, operator, value


def return_label(statements):
    for statement in statements:
        if isinstance(statement, ast.Return):
            try:
                return ast.literal_eval(statement.value)
            except ValueError:
                return None
    return None


def parse_block(statements, lines):
    for statement in statements:
        if isinstance(statement, ast.If):
            return parse_chain(statement, lines)
        if isinstance(statement, ast.Return):
            return {'leaf': True, 'label': return_label([statement]), 'feature': None, 'branches': [], 'fallback': None, 'meta': {}}
    return {'leaf': True, 'label': None, 'feature': None, 'branches': [], 'fallback': None, 'meta': {}}


def parse_chain(first, lines):
    meta = read_meta(lines, first.lineno)
    branches = []
    feature = None
    fallback = None
    current = first
    while current is not None:
        index, operator, value = parse_condition(current.test)
        if feature is None:
            feature = index
        branches.append({'op': operator, 'value': value, 'child': parse_block(current.body, lines)})
        orelse = current.orelse
        if len(orelse) == 1 and isinstance(orelse[0], ast.If):
            current = orelse[0]
        else:
            fallback = return_label(orelse)
            current = None
    return {'leaf': False, 'label': None, 'feature': feature, 'branches': branches, 'fallback': fallback, 'meta': meta}


def parse_rules(source):
    module = ast.parse(source)
    function = None
    for node in module.body:
        if isinstance(node, ast.FunctionDef) and node.name == 'findDecision':
            function = node
    if function is None:
        raise ValueError('Brak funkcji findDecision w regulach Chefboost')
    return parse_block(function.body, source.split('\n'))


def compare(column, operator, value):
    if operator == '<=':
        return column <= value
    if operator == '<':
        return column < value
    if operator == '>':
        return column > value
    if operator == '>=':
        return column >= value
    if operator == '==':
        return column == value
    return column != value


def branch_order(branch):
    return OPERATOR_ORDER[branch['op']]


def build_rule_tree(parsed, X, y, n_classes):
    nodes = []

    def visit(parsed_node, indices, depth):
        counts = np.bincount(y[indices], minlength=n_classes)
        node = {
            'id': len(nodes),
            'depth': depth,
            'samples': int(len(indices)),
            'counts': [int(count) for count in counts],
            'leaf': parsed_node['leaf'],
            'label': parsed_node['label'],
            'feature': parsed_node['feature'],
            'fallback': parsed_node['fallback'],
            'children': [],
        }
        nodes.append(node)
        if parsed_node['leaf']:
            return node
        column = X[indices, parsed_node['feature']]
        remaining = np.ones(len(indices), dtype=bool)
        for branch in sorted(parsed_node['branches'], key=branch_order):
            mask = remaining & compare(column, branch['op'], branch['value'])
            remaining = remaining & ~mask
            child = visit(branch['child'], indices[mask], depth + 1)
            node['children'].append({'op': branch['op'], 'value': branch['value'], 'node': child})
        return node

    visit(parsed, np.arange(len(y)), 0)
    return nodes


def majority_index(node):
    return int(np.argmax(node['counts']))


def predict_indices(root, X, class_index):
    result = np.zeros(len(X), dtype=int)

    def visit(node, indices):
        if len(indices) == 0:
            return
        if node['leaf'] or not node['children']:
            result[indices] = class_index.get(node['label'], majority_index(node))
            return
        column = X[indices, node['feature']]
        remaining = np.ones(len(indices), dtype=bool)
        for child in node['children']:
            mask = remaining & compare(column, child['op'], child['value'])
            remaining = remaining & ~mask
            visit(child['node'], indices[mask])
        if remaining.any():
            result[indices[remaining]] = class_index.get(node['fallback'], majority_index(node))

    visit(root, np.arange(len(X)))
    return result


def entropy(counts):
    total = float(sum(counts))
    if total <= 0:
        return 0.0
    result = 0.0
    for count in counts:
        if count > 0:
            share = count / total
            result -= share * math.log2(share)
    return result


def node_gain(node):
    total = float(node['samples'])
    if total <= 0 or not node['children']:
        return 0.0, 0.0
    weighted = 0.0
    split_info = 0.0
    for child in node['children']:
        size = float(child['node']['samples'])
        if size > 0:
            share = size / total
            weighted += share * entropy(child['node']['counts'])
            split_info -= share * math.log2(share)
    gain = entropy(node['counts']) - weighted
    ratio = 0.0
    if split_info > 0:
        ratio = gain / split_info
    return gain, ratio


def short_number(value):
    return f'{float(value):.4g}'


def describe_condition(feature, child):
    operator = child['op']
    value = child['value']
    if operator in ('<=', '<', '>', '>='):
        return f'{feature} {operator} {short_number(value)}'
    if operator == '==':
        return f'{feature} = {value}'
    return f'{feature} {operator} {value}'


def child_label(child):
    operator = child['op']
    if operator in ('<=', '<'):
        return 'tak'
    if operator in ('>', '>='):
        return 'nie'
    return str(child['value'])


class ChefboostTreeModel(BaseTreeModel):
    algorithm = ''
    show_gain_ratio = False
    single_caption = 'Pojedyncze drzewo zbudowane przez bibliotekę Chefboost.'

    def build_estimator(self):
        raise NotImplementedError

    def fit(self, X, y, feature_names, class_names):
        self.feature_names = list(feature_names)
        self.class_names = list(class_names)
        data = np.asarray(X, dtype=float)
        targets = np.asarray(y, dtype=int)
        labels = [self.class_names[int(index)] for index in targets]
        source = train_rules(data, labels, self.feature_names, self.algorithm, self.params['max_depth'])
        self.rules_source = source
        self.rule_nodes = build_rule_tree(parse_rules(source), data, targets, len(self.class_names))
        self.class_index = {}
        for index in range(len(self.class_names)):
            self.class_index[self.class_names[index]] = index
        return self

    def predict(self, X):
        return predict_indices(self.rule_nodes[0], np.asarray(X, dtype=float), self.class_index)

    def score(self, X, y):
        predicted = self.predict(X)
        return float(np.mean(predicted == np.asarray(y, dtype=int)))

    def feature_importances(self):
        totals = [0.0] * len(self.feature_names)
        for node in self.rule_nodes:
            if not node['leaf'] and node['children']:
                gain, ratio = node_gain(node)
                totals[node['feature']] += node['samples'] * gain
        total = sum(totals)
        if total <= 0:
            return totals
        return [value / total for value in totals]

    def structure_info(self):
        leaves = 0
        depth = 0
        for node in self.rule_nodes:
            if node['leaf'] or not node['children']:
                leaves += 1
            if node['depth'] > depth:
                depth = node['depth']
        return {'rows': [
            ('Liczba węzłów drzewa', len(self.rule_nodes)),
            ('Liczba liści drzewa', leaves),
            ('Głębokość drzewa', depth),
        ]}

    def describe_counts(self, node):
        parts = []
        for index in range(len(self.class_names)):
            parts.append(self.class_names[index] + ' ' + str(node['counts'][index]))
        return ', '.join(parts)

    def build_nodes(self):
        nodes = {}
        for node in self.rule_nodes:
            samples = node['samples']
            distribution = self.describe_counts(node)
            dominant = self.class_names[majority_index(node)]
            impurity = entropy(node['counts'])
            if node['leaf'] or not node['children']:
                label = node['label'] or dominant
                nodes[node['id']] = {
                    'leaf': True,
                    'title': str(label),
                    'lines': [f'n = {samples}'],
                    'hover_title': 'Liść',
                    'hover_lines': [
                        f'Przewidywana klasa: {label}',
                        f'Próbek treningowych: {samples}',
                        f'Rozkład klas: {distribution}',
                        f'Entropia: {impurity:.3f}',
                    ],
                    'children': [],
                }
                continue
            feature = self.feature_names[node['feature']]
            gain, ratio = node_gain(node)
            first = node['children'][0]
            if first['op'] in ('<=', '<'):
                question = f'Pytanie: czy {describe_condition(feature, first)}?'
                lines = [f'{first["op"]} {short_number(first["value"])}']
                routing = 'Tak: próbka idzie w lewo, nie: w prawo'
            else:
                question = f'Pytanie: jaką wartość ma cecha {feature}?'
                lines = [f'{len(node["children"])} gałęzie']
                routing = 'Próbka idzie do gałęzi o pasującej wartości'
            hover = [
                question,
                routing,
                f'Próbek treningowych: {samples}',
                f'Rozkład klas: {distribution}',
                f'Dominująca klasa: {dominant}',
                f'Entropia: {impurity:.3f}',
                f'Zysk informacji: {gain:.3f}',
            ]
            if self.show_gain_ratio:
                hover.append(f'Współczynnik zysku (gain ratio): {ratio:.3f}')
            children = []
            for child in node['children']:
                children.append({
                    'target': child['node']['id'],
                    'label': child_label(child),
                    'condition': describe_condition(feature, child),
                })
            nodes[node['id']] = {
                'leaf': False,
                'title': feature,
                'lines': lines,
                'hover_title': 'Węzeł decyzyjny',
                'hover_lines': hover,
                'children': children,
            }
        return nodes
