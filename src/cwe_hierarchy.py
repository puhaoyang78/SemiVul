from collections import defaultdict, deque
from functools import lru_cache
from xml.etree import ElementTree
from zipfile import ZipFile


HIERARCHY_VIEW = '1000'
FINE = frozenset(('Base', 'Variant'))
COARSE = frozenset(('Class', 'Pillar'))


class CWEHierarchy:
    def __init__(self, archive):
        with ZipFile(archive) as package, package.open(package.namelist()[0]) as stream:
            root = ElementTree.parse(stream).getroot()
        self.version = root.attrib['Version']
        self.date = root.attrib['Date']
        self.level = {}
        self.status = {}
        self.names = {}
        self.edges = []
        self.memberships = []
        self.parents = defaultdict(set)
        nodes = root.findall('./{*}Weaknesses/{*}Weakness')
        for node in nodes:
            cwe = 'CWE-' + node.attrib['ID']
            self.level[cwe] = node.attrib['Abstraction']
            self.status[cwe] = node.attrib['Status']
            self.names[cwe] = node.attrib['Name']
            for relation in node.findall('./{*}Related_Weaknesses/{*}Related_Weakness'):
                nature = relation.attrib['Nature']
                if nature not in ('ChildOf', 'ParentOf'):
                    continue
                other = 'CWE-' + relation.attrib['CWE_ID']
                child, parent = (cwe, other) if nature == 'ChildOf' else (other, cwe)
                view = relation.attrib['View_ID']
                self.edges.append((child, parent, view, nature, relation.get('Ordinal', '')))
        self.weaknesses = frozenset(self.level)
        for child, parent, view, _, _ in self.edges:
            if view == HIERARCHY_VIEW and child in self.weaknesses and parent in self.weaknesses:
                self.parents[child].add(parent)
        for node in root.findall('./{*}Groupings/{*}Grouping'):
            cwe = 'CWE-' + node.attrib['ID']
            self.level[cwe] = 'Grouping'
            self.status[cwe] = node.attrib['Status']
            self.names[cwe] = node.attrib['Name']
            for member in node.findall('./{*}Relationships/{*}Has_Member'):
                self.memberships.append((cwe, 'CWE-' + member.attrib['CWE_ID'], member.attrib['View_ID']))

    @lru_cache(maxsize=None)
    def ancestors(self, cwe):
        """Shortest distance to every ancestor in this view, retaining all parents."""
        distances = {cwe: 0}
        pending = deque([cwe])
        while pending:
            child = pending.popleft()
            for parent in sorted(self.parents.get(child, ())):
                if parent not in distances:
                    distances[parent] = distances[child] + 1
                    pending.append(parent)
        distances.pop(cwe)
        return distances

    def is_fine(self, cwe):
        return self.level.get(cwe) in FINE and self.status[cwe] not in ('Deprecated', 'Obsolete')

    def candidates(self, fine_types):
        result = defaultdict(set)
        for fine in fine_types:
            for parent in self.ancestors(fine):
                if self.level[parent] in COARSE and self.status[parent] not in ('Deprecated', 'Obsolete'):
                    result[parent].add(fine)
        return dict(result)
