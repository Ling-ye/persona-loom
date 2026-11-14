"""Conservative side attribution for the legacy unscoped preference field."""
from copy import deepcopy
import re


def resolve_legacy_claim_scope(row, raw):
    """Keep the raw review intact; move only explicitly rejected-side claims.

    New reviews have separate fields. Never reinterpret a claim in their chosen
    field, even when it mentions the other answer. Legacy prose must name only
    the rejected index and have an error quotation unique to that response.
    """
    result = deepcopy(raw)
    moved = []
    chosen = result.get('chosen_index')
    if 'rejected_unsupported_claims' in raw or chosen not in (0, 1):
        return result, moved
    rejected = 1 - chosen
    quote = result.get('rejected_quote', '')
    answers = [c['response'] for c in row['candidates']]
    unique_quote = bool(quote and quote in answers[rejected] and quote not in answers[chosen])
    remaining = []
    for claim in result.get('unsupported_claims', []):
        prefix = re.match(r'^\s*回答\s*([01])(?!\d)', claim)
        mentions = set(re.findall(r'回答\s*([01])(?!\d)', claim))
        ambiguous = re.search(r'另一|双方|两方|两者|chosen|优选|被选', claim, re.I)
        if (unique_quote and prefix and int(prefix[1]) == rejected and
                mentions == {str(rejected)} and not ambiguous):
            moved.append(claim)
        else:
            remaining.append(claim)
    result['unsupported_claims'] = remaining
    result['rejected_unsupported_claims'] = moved.copy()
    return result, moved
