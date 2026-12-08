from collections import defaultdict

import numpy as np


KS = (1, 5, 10, 20)


def candidate_masks(rows):
    n = len(rows)
    projects = np.array([row['project'] for row in rows])
    labels = np.array([int(row['label']) for row in rows])
    allowed = ~np.eye(n, dtype=bool)
    # ReVeal's raw hash is recorded separately from commit identifiers.
    for field in ('commit', 'cves', 'source_group'):
        groups = defaultdict(list)
        for i, row in enumerate(rows):
            for value in filter(None, row[field].split('|')):
                groups[value].append(i)
        for group in groups.values():
            allowed[np.ix_(group, group)] = False
    return allowed, projects, labels


def same_class_rates(allowed, labels, project_index):
    """Expected agreement with one random eligible neighbor in each project."""
    n, g = len(labels), int(project_index.max()) + 1
    rates = np.full((n, g), np.nan)
    for group in range(g):
        ids = np.flatnonzero(project_index == group)
        usable = allowed[:, ids]
        denominators = usable.sum(axis=1)
        matches = (usable & (labels[:, None] == labels[ids])).sum(axis=1)
        np.divide(matches, denominators, out=rates[:, group], where=denominators > 0)
    return rates


def nearest_statistics(vectors, rows, ks=KS, scopes=('all', 'within_project', 'cross_project')):
    allowed, projects, labels = candidate_masks(rows)
    if vectors.shape[0] != len(rows) or not np.isfinite(vectors).all():
        raise ValueError('Embedding matrix does not match the independent validation rows')
    _, project_index = np.unique(projects, return_inverse=True)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError('Cannot compute cosine with zero-norm vectors')
    vectors = vectors / norms
    similarities = vectors @ vectors.T
    same_project = projects[:, None] == projects
    same_label = labels[:, None] == labels
    project_expected = same_class_rates(allowed, labels, project_index)
    masks = {'all': allowed, 'within_project': allowed & same_project, 'cross_project': allowed & ~same_project}
    output = []
    for scope in scopes:
        mask = masks[scope]
        eligible = mask.sum(axis=1)
        random_label = np.divide((mask & same_label).sum(axis=1), eligible,
                                 out=np.full(len(rows), np.nan), where=eligible > 0)
        random_project = np.divide((mask & same_project).sum(axis=1), eligible,
                                   out=np.full(len(rows), np.nan), where=eligible > 0)
        # Stable ordering gives deterministic ties on equal cosines.
        order = np.argsort(-np.where(mask, similarities, -np.inf), axis=1, kind='stable')[:, :max(ks)]
        q = np.arange(len(rows))[:, None]
        for k in ks:
            neighbors = order[:, :k]
            label_match = same_label[q, neighbors].mean(axis=1)
            project_match = same_project[q, neighbors].mean(axis=1)
            matched_random = project_expected[q, project_index[neighbors]].mean(axis=1)
            for subset, chosen in [('all', eligible >= k), ('negative', (eligible >= k) & (labels == 0)),
                                   ('positive', (eligible >= k) & (labels == 1))]:
                count = int(chosen.sum())
                scores = {'project_agreement': project_match, 'project_random': random_project,
                          'label_agreement': label_match, 'label_random': random_label,
                          'label_random_project_matched': matched_random}
                output.append({'scope': scope, 'k': k, 'query_class': subset, 'queries': count,
                               **{key: float(value[chosen].mean()) if count else None for key, value in scores.items()}})
    return output
