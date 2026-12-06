"""Small versioned envelopes for opt-in retained-query correlation.

Sensor headers are deliberately not repurposed as command timestamps.
"""
import json
import hashlib


class SearchMiss(ValueError):
    """Valid perception/evidence has not supplied a confirmed matching target."""


class UnsupportedSearch(ValueError):
    """The requested category is outside this configured-inventory profile."""


def retry_evidence(summary, category):
    """Fingerprint retained visual evidence, never heartbeat/map reprojections.

    Pending tracks and other categories cannot make a failed gallery informative.
    Include source boxes/labels as well as view IDs: an existing view may finish
    cataloguing after the stationary query evaluated its earlier contents.
    """
    wanted = str(category).strip().lower().replace(' ', '_')
    eligible = {item['object_id']: item['label']
                for item in summary.get('landmarks', [])
                if item.get('confirmed', True) and not item.get('conflicted', False)
                and item.get('label') == wanted}
    records = []
    for view in summary.get('views', []):
        for observation in view.get('observations', []):
            oid = observation.get('object_id')
            if oid in eligible:
                records.append(dict(object_id=oid, label=eligible[oid],
                                    view_id=view['view_id'],
                                    box=observation.get('box'),
                                    labels=sorted(observation.get('labels', [])),
                                    label_boxes=observation.get('label_boxes', {}),
                                    label_completeness=observation.get('label_completeness', {})))
    encoded = json.dumps(sorted(records, key=lambda x: (x['object_id'], x['view_id'])),
                         sort_keys=True, allow_nan=False, separators=(',', ':'))
    return dict(category=wanted, epoch=summary.get('epoch', 0),
                signature=hashlib.sha256(encoded.encode()).hexdigest())


def metadata(token, outcome, reason, *, retry=None):
    item = dict(retained_v=1, token=token, outcome=outcome, reason=reason)
    if retry is not None:
        item['retry'] = retry
    return json.dumps(item,
                      ensure_ascii=False, allow_nan=False)


def read_metadata(text):
    try:
        item = json.loads(text)
        if (isinstance(item, dict) and item.get('retained_v') == 1
                and isinstance(item.get('token'), str) and item['token']
                and item.get('outcome') in ('selected', 'no_target', 'error', 'unsupported')):
            retry = item.get('retry')
            if retry is not None and not (
                    isinstance(retry, dict) and isinstance(retry.get('category'), str)
                    and retry['category'] and type(retry.get('epoch')) is int
                    and isinstance(retry.get('signature'), str) and len(retry['signature']) == 64):
                return None
            return item
    except (ValueError, TypeError):
        pass
    return None
